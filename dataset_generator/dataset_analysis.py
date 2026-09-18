"""
dataset_analysis.py
===================

Data-quality report for the WeightShield dataset (``dataset.csv``).

Read-only: the script never modifies the dataset. It prints the class
distribution (clean / suspicious counts and percentages), scans for
duplicate rows, missing values and infinite values, and exports:

* ``evaluation_artifacts/class_distribution.png``  bar chart of the classes
* ``evaluation_artifacts/feature_correlation.png`` correlation heatmap
* ``evaluation_artifacts/dataset_report.json``     machine-readable summary

The class distribution is printed from three complementary views:

* raw rows (one row = one checkpoint variant),
* per architecture (``base_model`` groups - every architecture contributes
  one clean row and its tampered variants),
* per attack family (from ``artifacts/dataset_metadata.csv`` when available,
  otherwise from the attack suffix of ``model_name``).

Usage::

    python dataset_analysis.py
    python dataset_analysis.py --dataset dataset.csv --artifacts-dir evaluation_artifacts
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless: save PNGs without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:  # running as a script (``python dataset_analysis.py``) / inside Colab
    from feature_extraction import FEATURE_COLUMNS
except ImportError:  # pragma: no cover - package style import
    from .feature_extraction import FEATURE_COLUMNS

LOGGER = logging.getLogger("weightshield.dataset_analysis")

HERE = Path(__file__).resolve().parent

LABEL_COLUMN = "label"
NAME_COLUMN = "model_name"
CLEAN_LABEL = 0
TAMPERED_LABEL = 1
LABEL_NAMES = {CLEAN_LABEL: "Clean", TAMPERED_LABEL: "Suspicious"}

DEFAULT_ARTIFACTS_DIR = HERE / "evaluation_artifacts"

#: Fallback mapping when ``artifacts/dataset_metadata.csv`` is unavailable:
#: known attack suffixes (longest first) are stripped from ``model_name``.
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


# ---------------------------------------------------------------------------
# Architecture groups
# ---------------------------------------------------------------------------
def load_base_models(frame: pd.DataFrame, dataset_dir: Path) -> pd.Series:
    """Architecture family of every row (authoritative metadata, else suffix).

    ``artifacts/dataset_metadata.csv`` maps ``model_name -> base_model`` and is
    preferred; the known-attack-suffix fallback keeps the script working with
    a bare ``dataset.csv``.
    """
    metadata_path = dataset_dir / "artifacts" / "dataset_metadata.csv"
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path)
        if {"model_name", "base_model"} <= set(metadata.columns):
            mapped = frame[NAME_COLUMN].map(
                dict(zip(metadata[NAME_COLUMN].astype(str), metadata["base_model"].astype(str)))
            )
            if mapped.notna().all():
                return mapped.astype(str)
        LOGGER.warning("metadata incomplete - falling back to suffix-based grouping")

    base = frame[NAME_COLUMN].astype(str).copy()
    for suffix in sorted(LEGACY_ATTACK_SUFFIXES, key=len, reverse=True):
        with_suffix = base.str.endswith(f"_{suffix}")
        base = base.where(~with_suffix, base.str[: -(len(suffix) + 1)])
    return base


# ---------------------------------------------------------------------------
# Quality scans
# ---------------------------------------------------------------------------
def scan_duplicates(frame: pd.DataFrame) -> Dict[str, object]:
    """Exact duplicate rows (identical feature vectors) and duplicate names."""
    duplicated_mask = frame.duplicated(subset=list(FEATURE_COLUMNS), keep=False)
    duplicate_names = (
        frame.loc[frame[NAME_COLUMN].duplicated(keep=False), NAME_COLUMN].astype(str).tolist()
    )
    return {
        "duplicate_feature_rows": int(frame.duplicated(subset=list(FEATURE_COLUMNS)).sum()),
        "duplicate_model_names": int(frame[NAME_COLUMN].duplicated().sum()),
        "duplicate_model_name_values": duplicate_names,
        "rows_involved_in_duplicates": int(duplicated_mask.sum()),
    }


def scan_missing(frame: pd.DataFrame) -> Dict[str, object]:
    """Missing (NaN) values per feature column."""
    counts = frame[list(FEATURE_COLUMNS)].isna().sum()
    return {
        "total_missing_cells": int(counts.sum()),
        "columns_with_missing": {
            column: int(count) for column, count in counts.items() if count > 0
        },
    }


def scan_infinite(frame: pd.DataFrame) -> Dict[str, object]:
    """Infinite values per feature column."""
    numeric = frame[list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    counts = np.isinf(numeric.to_numpy(dtype=np.float64)).sum(axis=0)
    return {
        "total_infinite_cells": int(counts.sum()),
        "columns_with_infinite": {
            column: int(count)
            for column, count in zip(list(FEATURE_COLUMNS), counts)
            if count > 0
        },
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_class_distribution(frame: pd.DataFrame, base_models: pd.Series, path: Path) -> None:
    """Class counts + percentages, per architecture stacked, per attack."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    fig.suptitle(
        "WeightShield dataset - class distribution", fontsize=14, fontweight="bold"
    )

    # 1. overall counts
    counts = frame[LABEL_COLUMN].value_counts().reindex([CLEAN_LABEL, TAMPERED_LABEL]).fillna(0)
    percentages = 100.0 * counts / counts.sum()
    bars = axes[0].bar(
        [LABEL_NAMES[int(label)] for label in counts.index],
        counts.to_numpy(),
        color=["#2e7d32", "#c62828"],
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, count, pct in zip(bars, counts, percentages):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + counts.max() * 0.02,
            f"{int(count)}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[0].set_title("Overall class counts")
    axes[0].set_ylabel("samples")
    axes[0].set_ylim(0, counts.max() * 1.22)

    # 2. rows per architecture, stacked clean/suspicious
    stacked = (
        pd.DataFrame({"base": base_models, "label": frame[LABEL_COLUMN]})
        .groupby("base")["label"]
        .agg(clean=lambda s: int((s == CLEAN_LABEL).sum()), suspicious=lambda s: int((s == TAMPERED_LABEL).sum()))
        .sort_values("suspicious", ascending=True)
    )
    axes[1].barh(
        stacked.index,
        stacked["clean"],
        color="#2e7d32",
        label="Clean",
        edgecolor="black",
        linewidth=0.4,
    )
    axes[1].barh(
        stacked.index,
        stacked["suspicious"],
        left=stacked["clean"],
        color="#c62828",
        label="Suspicious",
        edgecolor="black",
        linewidth=0.4,
    )
    axes[1].set_title("Rows per architecture family")
    axes[1].set_xlabel("samples")
    axes[1].legend(loc="lower right", fontsize=9)

    # 3. attack family distribution (suspicious rows only)
    attack = frame.loc[frame[LABEL_COLUMN] == TAMPERED_LABEL, NAME_COLUMN].astype(str)
    family = pd.Series(np.where(attack.str.contains("noise"), "noise", attack.str.rsplit("_", n=1).str[-1]))
    family_counts = family.value_counts()
    axes[2].bar(
        family_counts.index,
        family_counts.to_numpy(),
        color="#c62828",
        edgecolor="black",
        linewidth=0.6,
    )
    axes[2].set_title("Suspicious rows per attack family")
    axes[2].set_ylabel("samples")
    axes[2].tick_params(axis="x", rotation=35)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("class distribution chart -> %s", path)


def plot_correlation_heatmap(frame: pd.DataFrame, path: Path) -> None:
    """Pearson correlation heatmap of the 27 features (+ label)."""
    correlations = frame[list(FEATURE_COLUMNS) + [LABEL_COLUMN]].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(15.5, 12.5))
    sns.heatmap(
        correlations,
        ax=ax,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        xticklabels=True,
        yticklabels=True,
    )
    ax.set_title(
        "WeightShield dataset - feature correlation heatmap", fontsize=14, fontweight="bold",
        pad=14,
    )
    ax.tick_params(axis="x", rotation=90, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("correlation heatmap -> %s", path)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report(
    frame: pd.DataFrame,
    base_models: pd.Series,
    duplicates: Dict[str, object],
    missing: Dict[str, object],
    infinite: Dict[str, object],
) -> Dict[str, object]:
    """Assemble the machine-readable dataset report."""
    clean = int((frame[LABEL_COLUMN] == CLEAN_LABEL).sum())
    tampered = int((frame[LABEL_COLUMN] == TAMPERED_LABEL).sum())
    total = int(len(frame))

    per_architecture = (
        pd.DataFrame({"base": base_models, "label": frame[LABEL_COLUMN]})
        .groupby("base")
        .agg(
            rows=("label", "size"),
            clean=("label", lambda s: int((s == CLEAN_LABEL).sum())),
            suspicious=("label", lambda s: int((s == TAMPERED_LABEL).sum())),
        )
        .to_dict("index")
    )

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "rows": total,
            "columns": int(frame.shape[1]),
            "features": int(len(FEATURE_COLUMNS)),
            "feature_columns": list(FEATURE_COLUMNS),
            "architectures": int(base_models.nunique()),
        },
        "class_distribution": {
            "clean_count": clean,
            "suspicious_count": tampered,
            "total": total,
            "clean_pct": round(100.0 * clean / total, 3),
            "suspicious_pct": round(100.0 * tampered / total, 3),
            "imbalance_ratio_clean_to_suspicious": round(clean / max(tampered, 1), 3),
            "per_architecture": per_architecture,
        },
        "data_quality": {
            "duplicates": duplicates,
            "missing_values": missing,
            "infinite_values": infinite,
        },
        "notes": [
            "One row = one checkpoint variant (clean or tampered).",
            "Every architecture family contributes 1 clean row + tampered variants of the same attacks.",
            "Rows are grouped by architecture family (base_model); all variants of one architecture stay together in grouped splits.",
        ],
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WeightShield dataset quality report (class distribution, "
        "duplicates/missing/infinite scan, plots, JSON report)."
    )
    parser.add_argument("--dataset", default=str(HERE / "dataset.csv"), help="dataset CSV path")
    parser.add_argument(
        "--artifacts-dir",
        default=str(DEFAULT_ARTIFACTS_DIR),
        help="output folder for the PNG charts and dataset_report.json",
    )
    parser.add_argument("--quiet", action="store_true", help="reduce log verbosity")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        LOGGER.error("dataset not found at %s - run dataset_builder.py first", dataset_path)
        return 1
    frame = pd.read_csv(dataset_path)
    missing_columns = [
        column
        for column in (*FEATURE_COLUMNS, LABEL_COLUMN, NAME_COLUMN)
        if column not in frame.columns
    ]
    if missing_columns:
        LOGGER.error("%s is missing the columns: %s", dataset_path, missing_columns)
        return 1

    base_models = load_base_models(frame, dataset_path.parent)

    # ---- console report ---------------------------------------------------
    clean = int((frame[LABEL_COLUMN] == CLEAN_LABEL).sum())
    tampered = int((frame[LABEL_COLUMN] == TAMPERED_LABEL).sum())
    total = int(len(frame))
    print("\n" + "=" * 78)
    print("WeightShield dataset analysis")
    print("=" * 78)
    print(f"Dataset                : {dataset_path}")
    print(f"Shape                  : {frame.shape[0]} rows x {frame.shape[1]} columns")
    print(f"Architectures (groups) : {base_models.nunique()}")

    print("\nClass distribution")
    print("-" * 40)
    print(f"Clean      (label 0) : {clean:>5}  ({100.0 * clean / total:5.2f} %)")
    print(f"Suspicious (label 1) : {tampered:>5}  ({100.0 * tampered / total:5.2f} %)")
    print(f"Total                : {total:>5}")
    print(f"Imbalance ratio      : 1 : {tampered / max(clean, 1):.2f} (clean : suspicious)")

    duplicates = scan_duplicates(frame)
    missing = scan_missing(frame)
    infinite = scan_infinite(frame)

    print("\nData-quality scan")
    print("-" * 40)
    print(f"Duplicate rows (features)   : {duplicates['duplicate_feature_rows']}")
    print(f"Duplicate model_name values : {duplicates['duplicate_model_names']}")
    print(f"Missing values (NaN)        : {missing['total_missing_cells']}")
    print(f"Infinite values (Inf)       : {infinite['total_infinite_cells']}")

    # ---- artifacts --------------------------------------------------------
    artifacts_dir = Path(args.artifacts_dir)
    plot_class_distribution(frame, base_models, artifacts_dir / "class_distribution.png")
    plot_correlation_heatmap(frame, artifacts_dir / "feature_correlation.png")

    report = build_report(frame, base_models, duplicates, missing, infinite)
    report["artifacts"] = {
        "class_distribution_png": str(artifacts_dir / "class_distribution.png"),
        "feature_correlation_png": str(artifacts_dir / "feature_correlation.png"),
    }
    report_path = artifacts_dir / "dataset_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nArtifacts")
    print("-" * 40)
    print(f"Class distribution chart : {report['artifacts']['class_distribution_png']}")
    print(f"Correlation heatmap      : {report['artifacts']['feature_correlation_png']}")
    print(f"JSON report              : {report_path}")
    print("=" * 78 + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
