"""
models/model_zoo.py
===================

torchvision loading machinery plus the **checkpoint provenance** layer.

The list of models itself lives in :mod:`models.specs` (which covers torchvision
*and* Hugging Face); this module provides:

* downloading/loading the torchvision ImageNet checkpoints,
* turning a module into a flat ``state_dict`` of detached CPU tensors,
* finding the final classifier layer of an ``nn.Module``,
* recording exactly which checkpoint each row of the dataset came from
  (``artifacts/model_provenance.csv`` / ``MODEL_PROVENANCE.md``).

Typical use::

    from models.model_zoo import resolve_specs, load_pretrained_model, model_state_dict

    for spec in resolve_specs(["resnet18", "vgg16"]):
        model = load_pretrained_model(spec)
        state_dict = model_state_dict(model)
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn

try:  # torchvision is only needed for the torchvision provider
    import torchvision  # noqa: F401  (imported for a clear error message)
    from torchvision import models as tv_models
except ImportError as exc:  # pragma: no cover - dependency error path
    raise ImportError(
        "torchvision is required to download the pretrained CNN checkpoints.\n"
        "Install it with:  pip install torch torchvision"
    ) from exc

# Re-exported so that ``models.model_zoo`` remains the single import surface
# used by the rest of the package.
try:  # running as a script / inside Colab
    from models.specs import (  # noqa: F401
        ALIASES,
        CATEGORIES,
        MODEL_INDEX,
        MODEL_ZOO,
        PROVIDERS,
        TIERS,
        ModelSpec,
        get_spec,
        list_model_names,
        registry_summary,
        resolve_specs,
    )
except ImportError:  # pragma: no cover - package style import
    from .specs import (  # noqa: F401
        ALIASES,
        CATEGORIES,
        MODEL_INDEX,
        MODEL_ZOO,
        PROVIDERS,
        TIERS,
        ModelSpec,
        get_spec,
        list_model_names,
        registry_summary,
        resolve_specs,
    )

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# torchvision loading
# ---------------------------------------------------------------------------
def load_pretrained_model(
    spec: ModelSpec, device: str = "cpu", progress: bool = True
) -> nn.Module:
    """Download (if needed) and instantiate a pretrained torchvision model.

    Args:
        spec: Registry entry to build (must use the torchvision provider).
        device: Torch device string, ``"cpu"`` is enough for weight analysis.
        progress: Show the download progress bar of ``torchvision``.

    Returns:
        The model in ``eval()`` mode with pretrained weights loaded.

    Raises:
        ValueError: if the spec belongs to another provider.
        RuntimeError: if torchvision is too old or no pretrained checkpoint is
            registered for the architecture.
    """
    if spec.provider != "torchvision":
        raise ValueError(
            f"'{spec.name}' is provided by '{spec.provider}', not torchvision - "
            "use models.sources.load_weights() instead"
        )
    if not hasattr(tv_models, "get_model_weights"):
        raise RuntimeError(
            "torchvision >= 0.13 is required (the WeightsEnum API is missing). "
            "Please upgrade with: pip install -U torch torchvision"
        )

    builder = getattr(tv_models, spec.source_id, None)
    if builder is None:
        raise AttributeError(
            f"torchvision has no constructor named '{spec.source_id}' "
            "(your torchvision version may be too old)"
        )

    try:
        weights_enum = tv_models.get_model_weights(spec.source_id)
    except Exception as exc:  # noqa: BLE001 - re-raised with context below
        raise RuntimeError(
            f"no pretrained weights are registered for '{spec.name}'"
        ) from exc

    weights = getattr(weights_enum, "DEFAULT", None)
    if weights is None:  # pragma: no cover - defensive
        members = getattr(weights_enum, "__members__", {})
        weights = members.get("IMAGENET1K_V1")
    if weights is None:  # pragma: no cover - defensive
        raise RuntimeError(f"'{spec.name}' exposes no pretrained checkpoint to download")

    LOGGER.info("loading pretrained weights for %s ...", spec.name)
    model = builder(weights=weights, progress=progress)
    model.eval()
    if device:
        model.to(device)
    return model


def model_state_dict(
    model: nn.Module, device: str = "cpu", clone: bool = True
) -> Dict[str, torch.Tensor]:
    """Return the ``state_dict`` of ``model`` as detached CPU tensors.

    Args:
        model: Model to snapshot.
        device: Device the tensors are copied to.
        clone: Detach the tensors from the model's storage (recommended: the
            returned dict is then safe to keep while the model is deleted).
    """
    state_dict = model.state_dict()
    if device:
        state_dict = {k: v.to(device) for k, v in state_dict.items()}
    if clone:
        state_dict = {k: v.detach().clone() for k, v in state_dict.items()}
    return state_dict


def count_parameters(state_dict: Dict[str, torch.Tensor]) -> int:
    """Total number of scalar entries (parameters + buffers) in a state dict."""
    return int(sum(int(t.numel()) for t in state_dict.values() if torch.is_tensor(t)))


def get_final_layer_parameter_names(
    model: nn.Module, available_keys: Optional[Sequence[str]] = None
) -> List[str]:
    """Locate the parameters of the *final* (classifier) layer of a model.

    The search walks the module tree from the last child down and returns the
    parameters of the first leaf module it finds that owns parameters. This
    works for every torchvision architecture in the registry without hardcoding
    layer names:

    * ``resnet18``     -> ``["fc.weight", "fc.bias"]``
    * ``vgg19``        -> ``["classifier.6.weight", "classifier.6.bias"]``
    * ``densenet121``  -> ``["classifier.weight", "classifier.bias"]``
    * ``squeezenet1_1``-> ``["classifier.1.weight", "classifier.1.bias"]``

    Args:
        model: The network to inspect.
        available_keys: Optional state dict keys; the result is filtered against
            them (buffers such as BatchNorm statistics are never returned).
    """
    result: List[str] = []

    def _walk(module: nn.Module, prefix: str) -> List[str]:
        own = [prefix + name for name, _ in module.named_parameters(recurse=False)]
        if own:
            return own
        for child_name, child in reversed(list(module.named_children())):
            found = _walk(child, f"{prefix}{child_name}.")
            if found:
                return found
        return []

    result = _walk(model, "")
    if available_keys is not None:
        allowed = set(available_keys)
        result = [name for name in result if name in allowed]
    return result


# ---------------------------------------------------------------------------
# Checkpoint provenance
# ---------------------------------------------------------------------------
def checkpoint_cache_dir() -> Path:
    """Directory torch/torchvision stores downloaded checkpoints in."""
    try:
        from torch.hub import get_dir

        return Path(get_dir()) / "checkpoints"
    except Exception:  # pragma: no cover - very old torch versions
        return Path.home() / ".cache" / "torch" / "hub" / "checkpoints"


def huggingface_cache_dir() -> Path:
    """Root of the Hugging Face hub cache (``~/.cache/huggingface/hub``)."""
    env = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env:
        return Path(env)
    try:
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)
    except Exception:  # pragma: no cover - huggingface_hub not installed
        return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, streamed so multi-hundred-MB checkpoints are fine."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class WeightsProvenance:
    """Where the weights of one registry entry actually come from.

    Attributes:
        weights_variant: torchvision recipe that ``DEFAULT`` resolves to
            (``IMAGENET1K_V1`` / ``IMAGENET1K_V2``) or, for Hugging Face, the
            commit hash of the downloaded revision.
        checkpoint_file: Primary checkpoint file name.
        weight_files: ``name (MB)`` list of every weight file, with per-file
            SHA-256 appended when hashing was requested.
        sha256: SHA-256 of the primary checkpoint file (empty when not hashed).
    """

    model_name: str
    provider: str = ""
    source_id: str = ""
    family: str = ""
    category: str = ""
    weights_enum: str = ""
    weights_variant: str = ""
    num_params: int = 0
    checkpoint_file: str = ""
    url: str = ""
    weight_files: str = ""
    cache_dir: str = ""
    cached: bool = False
    file_size_bytes: int = 0
    sha256: str = ""

    @property
    def revision(self) -> str:
        """Hugging Face revision (alias of :attr:`weights_variant`)."""
        return self.weights_variant

    @property
    def sha256_short(self) -> str:
        """First 12 hex characters of the digest (matches file name suffixes)."""
        return self.sha256[:12] if self.sha256 else ""

    @property
    def size_mb(self) -> float:
        return self.file_size_bytes / 1e6

    def as_dict(self) -> Dict[str, object]:
        """Flat record for CSV/JSON storage."""
        return {
            "model_name": self.model_name,
            "provider": self.provider,
            "source_id": self.source_id,
            "family": self.family,
            "category": self.category,
            "weights_enum": self.weights_enum,
            "weights_variant": self.weights_variant,
            "revision": self.revision,
            "num_params": self.num_params,
            "checkpoint_file": self.checkpoint_file,
            "checkpoint_url": self.url,
            "weight_files": self.weight_files,
            "file_size_bytes": self.file_size_bytes,
            "sha256": self.sha256,
            "cached": self.cached,
            "cache_dir": self.cache_dir,
        }

    def as_markdown_row(self) -> str:
        variant = self.weights_variant
        if variant.endswith("V2"):
            variant = f"**{variant}**"
        version = variant or self.weight_files or "-"
        if version == self.weight_files:
            version = f"_{version}_"
        digest = f"`{self.sha256}`" if self.sha256 else (self.weight_files or "-")
        params = f"{self.num_params:,}" if self.num_params else "-"
        size = f"{self.size_mb:.1f}" if self.file_size_bytes else "-"
        return (
            f"| `{self.model_name}` | {self.provider} | `{self.source_id}` | {version} | "
            f"{params} | {size} | {digest} |"
        )


def describe_weights(spec: ModelSpec, compute_sha256: bool = False) -> WeightsProvenance:
    """Resolve the torchvision checkpoint a :class:`ModelSpec` downloads.

    No network access is needed: the file name/URL and expected parameter count
    come from the ``WeightsEnum`` metadata, and the local cache is only inspected
    to record whether the file is already present.
    """
    weights_enum = tv_models.get_model_weights(spec.source_id)
    weights = getattr(weights_enum, "DEFAULT", None)
    if weights is None:  # pragma: no cover - defensive
        weights = weights_enum.__members__.get("IMAGENET1K_V1")

    url = str(getattr(weights, "url", "") or "")
    meta = weights.meta if isinstance(getattr(weights, "meta", None), dict) else {}
    num_params = int(meta.get("num_params") or meta.get("params") or 0)

    checkpoint_file = Path(url).name if url else ""
    cache_dir = checkpoint_cache_dir()
    local_path = cache_dir / checkpoint_file if checkpoint_file else None
    cached = bool(local_path and local_path.is_file())
    size = int(local_path.stat().st_size) if cached and local_path else 0
    digest = sha256_file(local_path) if (cached and compute_sha256 and local_path) else ""

    return WeightsProvenance(
        model_name=spec.name,
        provider=spec.provider,
        source_id=spec.source_id,
        family=spec.family,
        category=spec.category,
        weights_enum=type(weights).__name__,
        weights_variant=str(getattr(weights, "name", "")),
        num_params=num_params,
        checkpoint_file=checkpoint_file,
        url=url,
        weight_files=f"{checkpoint_file} ({size / 1e6:.1f} MB)" if checkpoint_file else "",
        cache_dir=str(cache_dir),
        cached=cached,
        file_size_bytes=size,
        sha256=digest,
    )


def describe_hf_weights(
    spec: ModelSpec,
    directory: Path | str,
    revision: str,
    weight_files: Sequence[Path],
    num_params: int = 0,
    compute_sha256: bool = False,
) -> WeightsProvenance:
    """Provenance record for a Hugging Face checkpoint.

    Args:
        spec: Registry entry.
        directory: Local snapshot directory of the downloaded revision.
        revision: Commit hash of the downloaded revision.
        weight_files: The ``*.safetensors`` / ``pytorch_model.bin`` files used.
        num_params: Weight count of the checkpoint (0 = unknown).
        compute_sha256: Hash every weight file (slow for multi-GB repos).
    """
    directory = Path(directory)
    entries: List[str] = []
    total_bytes = 0
    primary = ""
    largest = -1
    primary_digest = ""
    for path in weight_files:
        size = int(path.stat().st_size) if path.exists() else 0
        total_bytes += size
        digest = ""
        if compute_sha256 and path.exists():
            digest = sha256_file(path)
        entries.append(f"{path.name} ({size / 1e6:.1f} MB){' sha256:' + digest if digest else ''}")
        if size > largest:
            largest = size
            primary = path.name
            primary_digest = digest or primary_digest

    url = f"https://huggingface.co/{spec.source_id}/tree/{revision}"
    return WeightsProvenance(
        model_name=spec.name,
        provider=spec.provider,
        source_id=spec.source_id,
        family=spec.family,
        category=spec.category,
        weights_enum="",
        weights_variant=revision,
        num_params=int(num_params),
        checkpoint_file=primary,
        url=url,
        weight_files="; ".join(entries),
        cache_dir=str(directory),
        cached=True,
        file_size_bytes=total_bytes,
        sha256=primary_digest,
    )


def describe_hf_weights_offline(
    spec: ModelSpec, compute_sha256: bool = False
) -> WeightsProvenance:
    """Provenance of a Hugging Face model from the local cache only.

    Used by ``--plan``/``--provenance`` before anything is downloaded: it reports
    what is cached locally (or that the checkpoint is still missing) without
    touching the network.
    """
    cache_root = huggingface_cache_dir() / ("models--" + spec.source_id.replace("/", "--"))
    snapshots = cache_root / "snapshots"
    revision = ""
    files: List[Path] = []
    if snapshots.is_dir():
        revisions = sorted((p for p in snapshots.iterdir() if p.is_dir()), key=lambda p: p.name)
        if revisions:
            revision = revisions[-1].name
            directory = revisions[-1]
            files = sorted(directory.glob("*.safetensors")) or sorted(directory.glob("*.bin"))
            if files:
                return describe_hf_weights(
                    spec,
                    directory=directory,
                    revision=revision,
                    weight_files=files,
                    num_params=0,
                    compute_sha256=compute_sha256,
                )
    return WeightsProvenance(
        model_name=spec.name,
        provider=spec.provider,
        source_id=spec.source_id,
        family=spec.family,
        category=spec.category,
        weights_variant=revision,
        weight_files="",
        cache_dir=str(cache_root),
        cached=False,
    )


def collect_provenance(
    specs: Optional[Sequence[ModelSpec]] = None,
    compute_sha256: bool = False,
    progress: bool = True,
    offline: bool = False,
) -> List[WeightsProvenance]:
    """Provenance record for every model of ``specs`` (defaults to the registry).

    Args:
        specs: Models to describe.
        compute_sha256: Also hash the checkpoint files.
        progress: Show a progress bar.
        offline: Only inspect the local caches, never the network.
    """
    specs = list(specs) if specs else list(MODEL_ZOO)
    records: List[WeightsProvenance] = []
    iterator: Iterable[ModelSpec] = specs
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(specs, desc="Checkpoint provenance", unit="model", ncols=100)
        except ImportError:  # pragma: no cover - tqdm is a declared dependency
            pass
    for spec in iterator:
        try:
            if spec.provider == "torchvision":
                records.append(describe_weights(spec, compute_sha256=compute_sha256))
            elif offline:
                records.append(
                    describe_hf_weights_offline(spec, compute_sha256=compute_sha256)
                )
            else:
                records.append(
                    WeightsProvenance(
                        model_name=spec.name,
                        provider=spec.provider,
                        source_id=spec.source_id,
                        family=spec.family,
                        category=spec.category,
                        weights_variant="",
                        weight_files="not downloaded yet",
                        cache_dir=str(huggingface_cache_dir()),
                        cached=False,
                    )
                )
        except Exception as exc:  # noqa: BLE001 - provenance must never break a run
            LOGGER.warning("could not describe %s: %s", spec.name, exc)
    return records


def provenance_markdown(
    records: Sequence[WeightsProvenance],
    dataset_path: str = "dataset.csv",
    generated_at: str = "",
    hash_checkpoints: bool = False,
) -> str:
    """Render the provenance records as a standalone markdown document."""
    v2 = sorted(
        record.model_name for record in records if record.weights_variant.endswith("V2")
    )
    cached = sum(1 for record in records if record.cached)
    lines: List[str] = [
        "# Pretrained weight provenance",
        "",
        f"Which checkpoints the rows of `{Path(dataset_path).name}` were built from, in a",
        "single place so it never has to be re-derived. Regenerated automatically by",
        "`dataset_builder.py` on every run (`--hash-checkpoints` fills in the SHA-256 column).",
        "",
    ]
    if generated_at:
        lines += [f"Generated: {generated_at}", ""]
    lines += [
        f"Models: {len(records)} ({cached} checkpoint files already in the local cache)",
        "",
        "* `torchvision` rows come from "
        "`torchvision.models.get_model_weights(<architecture>).DEFAULT` "
        "(official ImageNet checkpoints, `download.pytorch.org`).",
        "* `huggingface` rows come from the pinned hub revisions below "
        "(`huggingface_hub` + `safetensors`; the model class is never instantiated).",
        "* Weights are always analysed as **float32**; huge checkpoints are subsampled with the",
        "  deterministic `--max-elements` stride (recorded in the metadata file).",
        "",
        "| model | provider | source | version | params | MB | sha256 / files |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines += [record.as_markdown_row() for record in records]
    lines += [
        "",
        "## Notes",
        "",
        f"* `DEFAULT` resolves to the **V2** ImageNet recipe for: {', '.join(v2) if v2 else 'none'}.",
        "  This is the higher-accuracy retrained checkpoint, not V1. Pin the recipe by changing",
        "  `load_pretrained_model()` in `models/model_zoo.py` to use `weights_enum.IMAGENET1K_V1`.",
        "* Tampered rows (`label = 1`) contain **no other pretrained weights**: they are",
        "  in-process mutations of exactly these checkpoints, produced by `attacks/attacks.py`",
        "  with the seeded RNG described in the README, so they are reproducible byte-for-byte.",
        "* Checkpoints are cached (`torch.hub` for torchvision, `HF_HOME` for Hugging Face);",
        "  re-running the generator reuses them. Exact local paths are in",
        "  `artifacts/model_provenance.csv`.",
        "",
    ]
    return "\n".join(lines)
