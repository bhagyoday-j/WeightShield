"""
dataset_builder.py
==================

Entry point of the WeightShield dataset generator.

For every model of the registry (see :mod:`models.specs` - CNNs, vision
transformers, NLP encoders, LLMs, audio and multimodal models, from torchvision
*and* the Hugging Face hub) the builder

1. loads the pretrained weights (memory bounded, see :mod:`models.sources`),
2. extracts the clean statistical features (``label = 0``),
3. creates the five tampered variants A-E and re-extracts their features
   (``label = 1``),
4. checkpoints the results after every model so a crashed/interrupted run can be
   resumed with ``--resume``.

Outputs
-------
``dataset.csv``                      the dataset itself (9 columns, see below)
``MODEL_PROVENANCE.md``              which checkpoints were used (regenerated)
``artifacts/model_provenance.csv``   the same, machine readable
``artifacts/dataset_checkpoint.csv`` crash safe working copy
``artifacts/dataset_metadata.csv``   per row provenance: provider, family, attack
                                     parameters, modified weights, L2 delta
``artifacts/summary.json``           run summary (counts, failures, timings)
``artifacts/failures.json``          models that could not be processed

Dataset columns::

    model_name,mean,std,min,max,entropy,skewness,kurtosis,label

Usage::

    python dataset_builder.py --plan                      # what would be downloaded
    python dataset_builder.py --tier core                 # the recommended 30 models
    python dataset_builder.py --category cnn --max-size-mb 100
    python dataset_builder.py --provider huggingface --max-elements 20000000
    python dataset_builder.py --resume                    # continue an interrupted run
    python dataset_builder.py --train                     # also train the detectors
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import torch
from tqdm import tqdm

try:  # running as a script (``python dataset_builder.py``) or inside Colab
    from attacks.attacks import ATTACKS
    from feature_extraction import (
        DEFAULT_CHUNK_SIZE,
        DEFAULT_N_BINS,
        FEATURE_COLUMNS,
        extract_features,
    )
    from models.model_zoo import (
        WeightsProvenance,
        collect_provenance,
        describe_hf_weights_offline,
        describe_weights,
        provenance_markdown,
        registry_summary,
        resolve_specs,
    )
    from models.specs import CATEGORIES, ModelSpec, PROVIDERS, TIERS
    from models.sources import load_weights
    from tampering import DEFAULT_SEED, tamper_model
except ImportError:  # pragma: no cover - package style import (python -m ...)
    from .attacks.attacks import ATTACKS
    from .feature_extraction import (
        DEFAULT_CHUNK_SIZE,
        DEFAULT_N_BINS,
        FEATURE_COLUMNS,
        extract_features,
    )
    from .models.model_zoo import (
        WeightsProvenance,
        collect_provenance,
        describe_hf_weights_offline,
        describe_weights,
        provenance_markdown,
        registry_summary,
        resolve_specs,
    )
    from .models.sources import load_weights
    from .models.specs import CATEGORIES, ModelSpec, PROVIDERS, TIERS
    from .tampering import DEFAULT_SEED, tamper_model

LOGGER = logging.getLogger("weightshield.dataset")

HERE = Path(__file__).resolve().parent

#: Public dataset schema (``label``: 0 = clean, 1 = tampered).
DATASET_COLUMNS = ("model_name", *FEATURE_COLUMNS, "label")

#: Internal checkpoint schema: dataset columns + provenance.
CHECKPOINT_COLUMNS = ("base_model", *DATASET_COLUMNS, "attack")

CLEAN_LABEL = 0
TAMPERED_LABEL = 1

#: Weights analysed per model when a multi-billion-parameter checkpoint is loaded
#: without an explicit ``--max-elements`` (350M weights ~ 1.4 GB of float32, which
#: safely covers a 3.8B-parameter LLM on a laptop or a free Colab runtime).
DEFAULT_LARGE_MODEL_ELEMENTS = 350_000_000

#: Registry size (in millions of parameters) from which the automatic cap applies.
LARGE_MODEL_THRESHOLD_M = 1200.0


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
class DatasetBuilder:
    """Generate the steganographic-tampering dataset."""

    def __init__(
        self,
        model_names: Optional[Sequence[str]] = None,
        output_path: Path | str = HERE / "dataset.csv",
        artifacts_dir: Path | str = HERE / "artifacts",
        seed: int = DEFAULT_SEED,
        n_bins: int = DEFAULT_N_BINS,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_elements: Optional[int] = None,
        resume: bool = False,
        show_progress: bool = True,
        hash_checkpoints: bool = False,
        families: Optional[Sequence[str]] = None,
        categories: Optional[Sequence[str]] = None,
        providers: Optional[Sequence[str]] = None,
        tiers: Optional[Sequence[str]] = None,
        max_size_mb: Optional[int] = None,
    ) -> None:
        self.specs: List[ModelSpec] = resolve_specs(
            model_names,
            families=families,
            categories=categories,
            providers=providers,
            tiers=tiers,
            max_size_mb=max_size_mb,
        )
        if not self.specs:
            raise ValueError("the model selection is empty - relax the filters")
        self.output_path = Path(output_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.seed = int(seed)
        self.n_bins = int(n_bins)
        self.chunk_size = int(chunk_size)
        self.max_elements = max_elements
        self.resume = bool(resume)
        self.show_progress = bool(show_progress)
        self.hash_checkpoints = bool(hash_checkpoints)

        self.rows: List[Dict[str, object]] = []
        self.metadata: List[Dict[str, object]] = []
        self.failures: List[Dict[str, str]] = []
        self.completed: set[str] = set()
        #: accurate provenance per model, filled while the weights are loaded
        self.provenance: Dict[str, WeightsProvenance] = {}

    # -- paths -------------------------------------------------------------
    @property
    def checkpoint_path(self) -> Path:
        return self.artifacts_dir / "dataset_checkpoint.csv"

    @property
    def metadata_path(self) -> Path:
        return self.artifacts_dir / "dataset_metadata.csv"

    @property
    def summary_path(self) -> Path:
        return self.artifacts_dir / "summary.json"

    @property
    def failures_path(self) -> Path:
        return self.artifacts_dir / "failures.json"

    @property
    def provenance_path(self) -> Path:
        """Machine readable record of the pretrained checkpoints that were used."""
        return self.artifacts_dir / "model_provenance.csv"

    @property
    def provenance_markdown_path(self) -> Path:
        """Human readable provenance table, kept next to the code."""
        return HERE / "MODEL_PROVENANCE.md"

    # -- main flow ---------------------------------------------------------
    def run(self) -> pd.DataFrame:
        """Build the dataset and return it as a :class:`pandas.DataFrame`."""
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        torch.set_grad_enabled(False)  # weights only, no gradients needed
        self.provenance = {}
        self._write_provenance()

        if self.resume:
            self._load_checkpoint()

        LOGGER.info("processing %d model(s)\n%s", len(self.specs), registry_summary(self.specs))
        progress = tqdm(
            self.specs,
            desc="WeightShield dataset",
            unit="model",
            ncols=100,
            disable=not self.show_progress,
        )
        started = time.time()
        for spec in progress:
            if spec.name in self.completed:
                progress.set_postfix_str(f"{spec.name} [cached]")
                continue
            progress.set_postfix_str(spec.name)
            self._process_model(spec)
            self._save_checkpoint()

        frame = self._build_frame()
        self._write_outputs(frame, elapsed=time.time() - started)
        self._write_provenance()  # final, with the downloaded revisions/hashes
        print_summary(
            frame,
            self.failures,
            provenance_path=self.provenance_path,
            metadata=pd.DataFrame(self.metadata) if self.metadata else None,
        )
        return frame

    # -- per model ---------------------------------------------------------
    def _process_model(self, spec: ModelSpec) -> None:
        """Extract the clean row and all tampered rows of one model."""
        LOGGER.info(
            "===== %s (%s, %s, %s) =====", spec.name, spec.provider, spec.family, spec.category
        )
        started = time.time()
        loaded = None
        state_dict = None
        try:
            # ---- 1. weights --------------------------------------------
            max_elements = self.max_elements
            if max_elements is None and spec.approx_params >= LARGE_MODEL_THRESHOLD_M:
                # A 3.8B checkpoint would need ~15 GB of float32 RAM: analyse a
                # deterministic stride of it instead unless told otherwise.
                max_elements = DEFAULT_LARGE_MODEL_ELEMENTS
                LOGGER.warning(
                    "%s has ~%.1fB parameters: analysing at most %s weights "
                    "(use --max-elements to change this)",
                    spec.name,
                    spec.approx_params / 1000.0,
                    f"{max_elements:,}",
                )
            loaded = load_weights(
                spec,
                max_elements=max_elements,
                hash_checkpoints=self.hash_checkpoints,
                progress=self.show_progress,
            )
            state_dict = loaded.state_dict
            self.provenance[spec.name] = loaded.provenance
            LOGGER.info(
                "%s: %d weights analysed%s",
                spec.name,
                loaded.analyzed_elements,
                f" ({loaded.reduction_note})" if loaded.reduced else "",
            )
            context = self._context(spec, loaded)

            # ---- 2. clean row ------------------------------------------
            clean_features = self._features(state_dict)
            self.rows.append(
                self._row(spec.name, clean_features, CLEAN_LABEL, spec.name, "clean")
            )
            self.metadata.append(
                self._base_metadata(
                    spec.name, "clean", "Clean baseline", loaded.total_elements, context
                )
            )
            LOGGER.info(
                "%s (clean): mean=%.6g std=%.6g entropy=%.4f",
                spec.name,
                clean_features["mean"],
                clean_features["std"],
                clean_features["entropy"],
            )

            # ---- 3. tampered variants ----------------------------------
            variants = tamper_model(
                state_dict,
                spec.name,
                attacks=ATTACKS,
                seed=self.seed,
                chunk_size=self.chunk_size,
                final_layer_keys=loaded.final_layer_keys,
            )
            for variant in variants:
                features = self._features(variant.state_dict)
                self.rows.append(
                    self._row(
                        variant.name,
                        features,
                        TAMPERED_LABEL,
                        spec.name,
                        variant.attack.key,
                    )
                )
                meta = variant.as_metadata()
                meta.update(context)
                meta["label"] = TAMPERED_LABEL
                self.metadata.append(meta)
                LOGGER.info(
                    "%s: mean=%.6g std=%.6g entropy=%.4f (L2 delta %.4g)",
                    variant.name,
                    features["mean"],
                    features["std"],
                    features["entropy"],
                    variant.l2_delta,
                )

            self.completed.add(spec.name)
            LOGGER.info("%s finished in %.1fs", spec.name, time.time() - started)
        except Exception as exc:  # noqa: BLE001 - keep the run going
            LOGGER.error("failed to process %s: %s", spec.name, exc, exc_info=True)
            self.failures.append(
                {
                    "model_name": spec.name,
                    "provider": spec.provider,
                    "source_id": spec.source_id,
                    "stage": "load/features/tampering",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            # release the weights before the next model is loaded
            loaded = None
            state_dict = None
            gc.collect()

    def _context(self, spec: ModelSpec, loaded) -> Dict[str, object]:
        """Per-model bookkeeping copied into every metadata row."""
        return {
            "base_model": spec.name,
            "provider": spec.provider,
            "source_id": spec.source_id,
            "family": spec.family,
            "category": spec.category,
            "tier": spec.tier,
            "n_parameters": loaded.total_elements,
            "analyzed_elements": loaded.analyzed_elements,
            "reduced": loaded.reduced,
            "final_layer": ";".join(loaded.final_layer_keys),
        }

    def _features(self, state_dict) -> Dict[str, float]:
        """Feature vector of a state dict (see :mod:`feature_extraction`)."""
        return extract_features(
            state_dict,
            n_bins=self.n_bins,
            chunk_size=self.chunk_size,
        )

    @staticmethod
    def _row(
        name: str,
        features: Dict[str, float],
        label: int,
        base_model: str,
        attack_key: str,
    ) -> Dict[str, object]:
        """Build one dataset row (``_base_model``/``_attack`` are bookkeeping)."""
        row: Dict[str, object] = {"model_name": name}
        row.update({column: float(features[column]) for column in FEATURE_COLUMNS})
        row["label"] = int(label)
        row["_base_model"] = base_model
        row["_attack"] = attack_key
        return row

    @staticmethod
    def _base_metadata(
        name: str,
        attack_key: str,
        attack_label: str,
        n_parameters: int,
        context: Dict[str, object],
    ) -> Dict[str, object]:
        record: Dict[str, object] = {
            "model_name": name,
            "attack": attack_key,
            "attack_label": attack_label,
            "modified_elements": 0,
            "modified_share": 0.0,
            "targeted_elements": n_parameters,
            "l2_delta": 0.0,
            "max_abs_delta": 0.0,
            "mean_abs_delta": 0.0,
            "target_parameters": "",
            "label": CLEAN_LABEL,
        }
        record.update(context)
        return record

    # -- provenance --------------------------------------------------------
    def _write_provenance(self) -> None:
        """Record which pretrained checkpoints this dataset is built from.

        Written twice per run: once before any download (so even a failed run
        documents what it would use - Hugging Face entries then report the local
        cache state) and once at the end, with the revisions and hashes that were
        actually loaded.
        """
        records: List[WeightsProvenance] = []
        for spec in self.specs:
            record = self.provenance.get(spec.name)
            if record is None:
                try:
                    record = (
                        describe_weights(spec, compute_sha256=self.hash_checkpoints)
                        if spec.provider == "torchvision"
                        else describe_hf_weights_offline(
                            spec, compute_sha256=self.hash_checkpoints
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - never break a run
                    LOGGER.debug("provenance for %s unavailable: %s", spec.name, exc)
                    record = WeightsProvenance(
                        model_name=spec.name,
                        provider=spec.provider,
                        source_id=spec.source_id,
                        family=spec.family,
                        category=spec.category,
                    )
            records.append(record)

        try:
            write_csv(pd.DataFrame([record.as_dict() for record in records]), self.provenance_path)
            self.provenance_markdown_path.write_text(
                provenance_markdown(
                    records,
                    dataset_path=str(self.output_path),
                    generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    hash_checkpoints=self.hash_checkpoints,
                ),
                encoding="utf-8",
            )
        except OSError as exc:  # e.g. the markdown file is open in an editor
            LOGGER.warning("could not write the provenance files: %s", exc)
            return

        cached = sum(1 for record in records if record.cached)
        v2 = [r.model_name for r in records if r.weights_variant.endswith("V2")]
        LOGGER.info(
            "provenance: %d models (%d checkpoint files cached, V2 recipe: %s) -> %s",
            len(records),
            cached,
            ", ".join(v2) or "none",
            self.provenance_path,
        )

    # -- persistence -------------------------------------------------------
    def _save_checkpoint(self) -> None:
        """Persist intermediate results after every model (crash safety)."""
        if not self.rows:
            return
        checkpoint = pd.DataFrame(self.rows).rename(
            columns={"_base_model": "base_model", "_attack": "attack"}
        )
        checkpoint = checkpoint[list(CHECKPOINT_COLUMNS)]
        write_csv(checkpoint, self.checkpoint_path)
        if self.metadata:
            write_csv(pd.DataFrame(self.metadata), self.metadata_path)
        LOGGER.debug("checkpoint written (%d rows)", len(checkpoint))

    def _load_checkpoint(self) -> None:
        """Restore rows/metadata from a previous run and skip finished models."""
        if not self.checkpoint_path.exists():
            LOGGER.info("no checkpoint found, starting from scratch")
            return
        checkpoint = pd.read_csv(self.checkpoint_path)
        if checkpoint.empty:
            return
        self.rows = []
        for record in checkpoint.to_dict("records"):
            row = {column: record[column] for column in DATASET_COLUMNS}
            row["_base_model"] = record["base_model"]
            row["_attack"] = record["attack"]
            self.rows.append(row)
        self.completed = set(checkpoint["base_model"].astype(str))
        if self.metadata_path.exists():
            self.metadata = pd.read_csv(self.metadata_path).to_dict("records")
        LOGGER.info(
            "resumed checkpoint: %d rows from %d model(s)",
            len(self.rows),
            len(self.completed),
        )
        missing = [spec.name for spec in self.specs if spec.name not in self.completed]
        LOGGER.info("still to process: %d model(s)", len(missing))

    def _build_frame(self) -> pd.DataFrame:
        """Assemble and validate the final dataset frame."""
        if not self.rows:
            raise RuntimeError(
                "no rows were generated - every model failed. See the log output above."
            )
        frame = pd.DataFrame(self.rows)
        frame = frame[list(DATASET_COLUMNS)]
        validate_dataset(frame)
        return frame

    def _write_outputs(self, frame: pd.DataFrame, elapsed: float) -> None:
        """Write ``dataset.csv`` plus the run artifacts."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(frame, self.output_path)
        LOGGER.info("dataset written to %s", self.output_path)

        if self.metadata:
            write_csv(pd.DataFrame(self.metadata), self.metadata_path)

        clean = int((frame["label"] == CLEAN_LABEL).sum())
        tampered = int((frame["label"] == TAMPERED_LABEL).sum())
        summary = {
            "dataset_path": str(self.output_path),
            "provenance_path": str(self.provenance_path),
            "rows": int(frame.shape[0]),
            "columns": list(frame.columns),
            "clean_samples": clean,
            "tampered_samples": tampered,
            "models_requested": [spec.name for spec in self.specs],
            "models_completed": sorted(self.completed),
            "models_failed": self.failures,
            "categories": sorted({spec.category for spec in self.specs}),
            "families": sorted({spec.family for spec in self.specs}),
            "providers": sorted({spec.provider for spec in self.specs}),
            "tiers": sorted({spec.tier for spec in self.specs}),
            "reduced_models": sorted(
                spec.name
                for spec in self.specs
                if any(
                    meta.get("base_model") == spec.name and meta.get("reduced") is True
                    for meta in self.metadata
                )
            ),
            "attacks": [attack.key for attack in ATTACKS],
            "seed": self.seed,
            "entropy_bins": self.n_bins,
            "max_elements": self.max_elements,
            "elapsed_seconds": round(float(elapsed), 2),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.failures_path.write_text(
            json.dumps(self.failures, indent=2), encoding="utf-8"
        )
        LOGGER.info("summary written to %s", self.summary_path)


# ---------------------------------------------------------------------------
# Validation / reporting
# ---------------------------------------------------------------------------
def write_csv(frame: pd.DataFrame, path: Path | str) -> None:
    """Write a CSV, turning a locked file into an actionable error message.

    Raises:
        RuntimeError: if the target exists but cannot be written (it is open in
            Excel/an editor/a notebook). The checkpoint still holds every row,
            so re-running with ``--resume`` loses nothing.
    """
    try:
        frame.to_csv(path, index=False)
    except PermissionError as exc:
        raise RuntimeError(
            f"cannot write {path}: the file is open in another program "
            "(Excel, an editor, a notebook). Close it and re-run - all rows are "
            "preserved in the checkpoint, so nothing is lost."
        ) from exc


def validate_dataset(frame: pd.DataFrame) -> None:
    """Basic integrity checks on the generated dataset.

    Raises:
        ValueError: if the frame does not match the documented schema.
    """
    missing = [column for column in DATASET_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {missing}")
    if frame.empty:
        raise ValueError("dataset is empty")
    if frame["model_name"].duplicated().any():
        duplicates = frame.loc[frame["model_name"].duplicated(), "model_name"].tolist()
        raise ValueError(f"duplicated rows for: {duplicates[:5]}")

    numeric = frame[list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("dataset contains NaN or non numeric feature values")
    labels = set(frame["label"].astype(int).unique())
    if not labels <= {CLEAN_LABEL, TAMPERED_LABEL}:
        raise ValueError(f"unexpected labels: {sorted(labels)}")


def print_summary(
    frame: pd.DataFrame,
    failures: Sequence[Dict[str, str]] = (),
    provenance_path: Optional[Path | str] = None,
    metadata: Optional[pd.DataFrame] = None,
) -> None:
    """Print the human readable run summary required by the spec."""
    clean = int((frame["label"] == CLEAN_LABEL).sum())
    tampered = int((frame["label"] == TAMPERED_LABEL).sum())

    print("\n" + "=" * 78)
    print("WeightShield dataset summary")
    print("=" * 78)
    print(f"Total clean samples     : {clean}")
    print(f"Total tampered samples  : {tampered}")
    print(f"Total samples           : {clean + tampered}")
    print(f"Dataset shape           : {frame.shape}")
    print(f"Columns                 : {', '.join(frame.columns)}")
    print(f"Distinct models         : {frame['model_name'].nunique()}")
    if metadata is not None and not metadata.empty:
        per_category = (
            metadata.drop_duplicates("base_model")
            .groupby("category")["base_model"]
            .count()
            .sort_values(ascending=False)
        )
        print("Models per category     : " + ", ".join(f"{k}={v}" for k, v in per_category.items()))
        reduced = metadata.drop_duplicates("base_model").get("reduced")
        if reduced is not None and bool(reduced.any()):
            names = metadata.drop_duplicates("base_model").loc[reduced.astype(bool), "base_model"]
            print(f"Subsampled (--max-elements): {', '.join(map(str, names))}")
    if failures:
        print(f"Models failed           : {len(failures)} ({', '.join(f['model_name'] for f in failures)})")
    if provenance_path:
        print(f"Weights provenance      : {provenance_path} (see MODEL_PROVENANCE.md)")
    print("\nFirst 10 rows:")
    print(frame.head(10).to_string(index=False))
    print("=" * 78 + "\n")


def print_selection(specs: Sequence[ModelSpec]) -> None:
    """Print what a run would download (``--plan``)."""
    print("\n" + "=" * 100)
    print(f"Planned selection: {len(specs)} model(s)")
    print("=" * 100)
    print(f"{'model':<20}{'provider':<13}{'category':<20}{'family':<12}{'tier':<10}{'params':>10}{'MB':>7}")
    print("-" * 100)
    for spec in specs:
        print(
            f"{spec.name:<20}{spec.provider:<13}{spec.category:<20}{spec.family:<12}"
            f"{spec.tier:<10}{spec.approx_params:>9.0f}M{spec.approx_size_mb:>7}"
        )
    print("-" * 100)
    print(registry_summary(specs))
    estimated_rows = len(specs) * (1 + len(ATTACKS))
    print(
        f"\nDataset rows produced: {len(specs)} clean + {len(specs) * len(ATTACKS)} tampered "
        f"= {estimated_rows}"
    )
    print("=" * 100 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the WeightShield steganographic-tampering dataset "
        "from multi-family pretrained models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--models", nargs="*", default=None, help="explicit model names (default: registry)"
    )
    parser.add_argument(
        "--category", nargs="*", default=None, help=f"filter by category: {', '.join(CATEGORIES)}"
    )
    parser.add_argument("--family", nargs="*", default=None, help="filter by architecture family")
    parser.add_argument(
        "--provider", nargs="*", default=None, help=f"filter by provider: {', '.join(PROVIDERS)}"
    )
    parser.add_argument(
        "--tier", nargs="*", default=None, help=f"filter by cost tier: {', '.join(TIERS)}"
    )
    parser.add_argument(
        "--max-size-mb",
        type=int,
        default=None,
        help="skip models whose estimated download exceeds this size (e.g. 1000 for <1 GB)",
    )
    parser.add_argument("--output", default=str(HERE / "dataset.csv"), help="dataset CSV path")
    parser.add_argument(
        "--artifacts-dir",
        default=str(HERE / "artifacts"),
        help="folder for intermediate results, metadata and the run summary",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument(
        "--bins", type=int, default=DEFAULT_N_BINS, help="histogram bins for the entropy"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="elements per chunk while computing statistics / tampering",
    )
    parser.add_argument(
        "--max-elements",
        type=int,
        default=None,
        help="cap on the weights analysed per model (recommended for multi-GB LLMs)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue an interrupted run from the checkpoint"
    )
    parser.add_argument("--quiet", action="store_true", help="reduce log verbosity")
    parser.add_argument(
        "--hash-checkpoints",
        action="store_true",
        help="also record the SHA-256 of every checkpoint file in the provenance files",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="run the Random Forest / Isolation Forest evaluation afterwards",
    )
    parser.add_argument(
        "--plan", action="store_true", help="print the selection and its download size, then exit"
    )
    parser.add_argument(
        "--list-models", action="store_true", help="print the selection and exit"
    )
    parser.add_argument(
        "--provenance",
        action="store_true",
        help="print the checkpoint provenance table (from the local caches) and exit",
    )
    return parser.parse_args(argv)


def configure_logging(quiet: bool = False) -> None:
    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def _select(args: argparse.Namespace) -> List[ModelSpec]:
    return resolve_specs(
        args.models,
        families=args.family,
        categories=args.category,
        providers=args.provider,
        tiers=args.tier,
        max_size_mb=args.max_size_mb,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.quiet)

    if args.list_models or args.plan:
        try:
            specs = _select(args)
        except KeyError as exc:
            LOGGER.error("%s", exc)
            return 2
        if not specs:
            LOGGER.error("the selection is empty - relax the filters")
            return 2
        print_selection(specs)
        return 0

    if args.provenance:
        try:
            specs = _select(args)
        except KeyError as exc:
            LOGGER.error("%s", exc)
            return 2
        records = collect_provenance(
            specs, compute_sha256=args.hash_checkpoints, progress=False, offline=True
        )
        header = f"{'model':<20}{'provider':<12}{'source':<44}{'version':<16}{'params':>13}  cached"
        print(header)
        print("-" * len(header))
        for record in records:
            version = record.weights_variant or "-"
            print(
                f"{record.model_name:<20}{record.provider:<12}{record.source_id:<44}"
                f"{version[:14]:<16}{record.num_params:>13,}  {record.cached}"
            )
        v2 = [r.model_name for r in records if r.weights_variant.endswith("V2")]
        print("\nDEFAULT resolves to the V2 ImageNet recipe for: " + (", ".join(v2) or "none"))
        print("Provenance is only read from the local caches - nothing is downloaded here.")
        return 0

    try:
        builder = DatasetBuilder(
            model_names=args.models,
            output_path=args.output,
            artifacts_dir=args.artifacts_dir,
            seed=args.seed,
            n_bins=args.bins,
            chunk_size=args.chunk_size,
            max_elements=args.max_elements,
            resume=args.resume,
            show_progress=not args.quiet,
            hash_checkpoints=args.hash_checkpoints,
            families=args.family,
            categories=args.category,
            providers=args.provider,
            tiers=args.tier,
            max_size_mb=args.max_size_mb,
        )
    except KeyError as exc:
        LOGGER.error("%s", exc)
        return 2
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 2

    try:
        frame = builder.run()
    except RuntimeError as exc:
        LOGGER.error("%s", exc)
        return 1
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 1

    if args.train:
        try:
            try:  # script style import (``python dataset_builder.py``)
                from train_models import resolve_report_path, run_training
            except ImportError:  # package style import
                from .train_models import resolve_report_path, run_training

            run_training(args.output, report_path=resolve_report_path(args.output))
        except ImportError as exc:
            LOGGER.error("could not run the training step: %s", exc)
        except Exception as exc:  # noqa: BLE001 - training is optional
            LOGGER.error("training step failed: %s", exc, exc_info=True)

    LOGGER.info("done (%d rows)", frame.shape[0])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
