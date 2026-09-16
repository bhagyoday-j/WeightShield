"""
models/sources.py
=================

Provider agnostic access to the **weights** of a model, regardless of where they
come from.

Two providers are implemented:

``torchvision``
    The ImageNet CNNs, loaded through the ``WeightsEnum`` API (see
    :mod:`models.model_zoo`).

``huggingface``
    Vision transformers, NLP encoders, LLMs, audio and multimodal checkpoints,
    read straight from the Hugging Face hub with ``huggingface_hub`` +
    ``safetensors``. The model *class* is never instantiated and ``transformers``
    is not required - only the tensors are read, which is all the dataset needs
    and keeps memory usage low.

Large checkpoints
-----------------
A 3.8B-parameter LLM cannot be materialised as float32 in RAM (~15 GB). Every
model is therefore loaded through :func:`reduce_state_dict`, which applies a
deterministic **stride** to each tensor so that at most ``max_elements`` weights
are analysed. Reduction happens *while* reading (block by block), so the peak
memory stays around one block instead of the whole checkpoint.

The reduction is documented and reproducible: the same ``--max-elements`` value
always yields the same analysed subset, and the metadata file records how many
of the total weights were actually used.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch

try:  # running as a script / inside Colab
    from models.model_zoo import (
        WeightsProvenance,
        count_parameters,
        describe_hf_weights,
        describe_weights,
        get_final_layer_parameter_names,
        load_pretrained_model,
        model_state_dict,
    )
    from models.specs import ModelSpec
except ImportError:  # pragma: no cover - package style import
    from .model_zoo import (
        WeightsProvenance,
        count_parameters,
        describe_hf_weights,
        describe_weights,
        get_final_layer_parameter_names,
        load_pretrained_model,
        model_state_dict,
    )
    from .specs import ModelSpec

LOGGER = logging.getLogger(__name__)

#: Files pulled from the Hugging Face hub for weight analysis.
HF_ALLOW_PATTERNS = [
    "*.safetensors",
    "*.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "config.json",
]

#: Elements read per block while streaming a large tensor (~16 MB of float32).
DEFAULT_BLOCK_ELEMENTS = 4_000_000

#: Name fragments that identify embedding / normalisation weights so the final
#: classifier layer can be found automatically for Hugging Face checkpoints.
_EMBEDDING_HINTS = (
    "embed",
    "wte",
    "wpe",
    "word_embeddings",
    "position_embeddings",
    "token_embd",
    "patch_embed",
    "cls_token",
    "pos_embed",
    "relative_position",
    "mask_token",
)
_NORM_HINTS = ("norm", "ln_", "bn", "batchnorm", "running_", "layer_norm")


@dataclass
class LoadedWeights:
    """Weights of one model plus everything the dataset needs to know about it."""

    spec: ModelSpec
    state_dict: Dict[str, torch.Tensor]
    final_layer_keys: List[str]
    provenance: WeightsProvenance
    total_elements: int
    analyzed_elements: int
    reduced: bool = False

    @property
    def reduction_note(self) -> str:
        if not self.reduced or self.total_elements <= 0:
            return ""
        share = 100.0 * self.analyzed_elements / self.total_elements
        return f"{self.analyzed_elements:,} of {self.total_elements:,} weights ({share:.2f}%)"


# ---------------------------------------------------------------------------
# Final layer discovery (works without a model object)
# ---------------------------------------------------------------------------
def final_layer_keys_from_state_dict(
    state_dict: Dict[str, torch.Tensor], override: Optional[str] = None
) -> List[str]:
    """Find the classifier / output head of a checkpoint from its key names.

    The last 2-D weight that is neither an embedding nor a normalisation weight
    is taken to be the final layer (``classifier``, ``lm_head``,
    ``visual_projection``, ``classifier.6`` for VGG, ...). This works uniformly
    for torchvision and Hugging Face checkpoints, without instantiating the
    model.

    Args:
        state_dict: The weights (insertion order is used, which is the order in
            which the provider stores them).
        override: Explicit key to use instead of the heuristic.

    Returns:
        The ``.weight`` key plus its ``.bias`` when present; empty list when no
        candidate exists.
    """
    if override:
        keys = [key for key in (override, override[: -len("weight")] + "bias") if key in state_dict]
        if keys:
            return keys
        LOGGER.warning("final-layer override '%s' is not part of the state dict", override)

    candidates: List[str] = []
    for name, tensor in state_dict.items():
        if not name.endswith(".weight") or not torch.is_tensor(tensor):
            continue
        if tensor.ndim < 2 or tensor.numel() == 0:
            continue
        low = name.lower()
        if any(hint in low for hint in _EMBEDDING_HINTS):
            continue
        if any(hint in low for hint in _NORM_HINTS):
            continue
        candidates.append(name)

    if not candidates:
        return []
    last = candidates[-1]
    keys = [last]
    bias = last[: -len("weight")] + "bias"
    if bias in state_dict:
        keys.append(bias)
    return keys


# ---------------------------------------------------------------------------
# Memory bounding
# ---------------------------------------------------------------------------
def stride_tensor(tensor: torch.Tensor, step: int) -> torch.Tensor:
    """Deterministic subsample that **preserves the tensor's rank**.

    Dimension 0 is strided (tokens of an embedding table, output channels of a
    convolution, rows of a linear layer), so a reduced state dict still looks
    like a state dict: shapes stay meaningful and the final-layer discovery keeps
    working on it.

    The result is always made **contiguous**: some checkpoints (e.g. OpenAI CLIP)
    store weights as transposed views (dense but permuted strides), and a plain
    ``clone()`` keeps that layout. Non-contiguous tensors break in-place
    ``reshape(-1)`` based tampering, so the state dict is normalised here.
    """
    if step <= 1 or tensor.ndim == 0:
        return tensor.clone().contiguous()
    return tensor[::step].clone().contiguous()


def reduce_state_dict(
    state_dict: Dict[str, torch.Tensor], max_elements: Optional[int]
) -> Tuple[Dict[str, torch.Tensor], bool]:
    """Cap the analysed weight count with a deterministic per-tensor stride.

    Non-float buffers (integer bookkeeping tensors) are always kept, they are
    tiny and are needed to prove that tampering left them alone.

    Args:
        state_dict: Weights to (possibly) reduce.
        max_elements: Maximum number of floating point elements to keep.

    Returns:
        ``(state_dict, reduced)`` - ``reduced`` is ``True`` when a stride was
        applied. Reduced tensors keep their original rank.
    """
    if not max_elements or max_elements <= 0:
        return state_dict, False

    total = int(
        sum(
            t.numel()
            for t in state_dict.values()
            if torch.is_tensor(t) and t.is_floating_point()
        )
    )
    if total <= max_elements:
        return state_dict, False

    step = int(math.ceil(total / float(max_elements)))
    reduced: Dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor) or not tensor.is_floating_point():
            reduced[name] = tensor
            continue
        reduced[name] = stride_tensor(tensor, step)
    LOGGER.info(
        "reduced state dict with row stride %d (%d -> %d elements)",
        step,
        total,
        count_parameters(reduced),
    )
    return reduced, True


# ---------------------------------------------------------------------------
# Hugging Face loading
# ---------------------------------------------------------------------------
def download_hf_snapshot(spec: ModelSpec, progress: bool = True) -> Tuple[Path, str]:
    """Download (or reuse) the weight files of a Hugging Face checkpoint.

    Returns:
        ``(local_directory, revision)`` where ``revision`` is the commit hash
        recorded in the hub cache path.

    Raises:
        RuntimeError: if the download fails (with a hint for gated repositories).
    """
    # These must be set *before* huggingface_hub is imported (its constants are
    # read at import time), otherwise the progress bars/warnings still appear.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if not progress:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError(
            "huggingface_hub is required for Hugging Face models.\n"
            "Install it with:  pip install huggingface_hub safetensors"
        ) from exc

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    try:
        local = snapshot_download(
            repo_id=spec.source_id,
            allow_patterns=HF_ALLOW_PATTERNS,
            token=token,
        )
    except Exception as exc:  # noqa: BLE001 - re-raised with actionable context
        hint = ""
        if "gated" in str(exc).lower() or "401" in str(exc) or "403" in str(exc):
            hint = (
                "\nThis repository is gated: accept its licence on huggingface.co and "
                "export HF_TOKEN=<your token> before running."
            )
        raise RuntimeError(
            f"could not download '{spec.source_id}' from the Hugging Face hub: {exc}{hint}"
        ) from exc

    directory = Path(local)
    revision = directory.name
    if directory.parent.name == "snapshots":  # models--org--name/snapshots/<commit>
        revision = directory.name
    return directory, revision


def find_weight_files(directory: Path) -> Tuple[List[Path], Optional[Path]]:
    """Locate the weight files of a snapshot and the optional index file."""
    index = None
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        candidate = directory / name
        if candidate.exists():
            index = candidate
            break

    if index is not None:
        mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        ordered_files: List[Path] = []
        seen = set()
        for file_name in mapping.values():
            path = directory / file_name
            if path.name not in seen and path.exists():
                seen.add(path.name)
                ordered_files.append(path)
        if ordered_files:
            return ordered_files, index

    files = sorted(directory.glob("*.safetensors")) or sorted(directory.glob("*.bin"))
    if not files:
        raise RuntimeError(
            f"no safetensors/pytorch_model.bin file found in {directory} "
            "(the repository may store weights in another format)"
        )
    return files, index


def _key_order(index: Optional[Path], files: Sequence[Path]) -> Optional[List[str]]:
    """Weight order declared by an index file (used for reproducible iteration)."""
    if index is None:
        return None
    try:
        mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
    except Exception:  # noqa: BLE001 - ordering is a nicety, not a requirement
        return None
    return list(mapping)


def _load_safetensors(
    files: Sequence[Path], max_elements: Optional[int], block_elements: int
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Read safetensors files, upcast to float32 and optionally reduce.

    Returns:
        ``(state_dict, total_weight_count)`` where the count is the *full* number
        of weights in the checkpoint (not the reduced number).
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError(
            "safetensors is required to read Hugging Face checkpoints.\n"
            "Install it with:  pip install safetensors"
        ) from exc

    # ---- pass 1: shapes only (no data is read) ---------------------------
    shapes: Dict[str, Tuple[int, ...]] = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                shapes[key] = tuple(handle.get_slice(key).get_shape())

    total = int(sum(math.prod(shape) for shape in shapes.values()))
    step = 1
    if max_elements and total > max_elements:
        step = int(math.ceil(total / float(max_elements)))

    # ---- pass 2: read, upcast, subsample ---------------------------------
    state_dict: Dict[str, torch.Tensor] = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                shape = shapes[key]
                numel = int(math.prod(shape)) if shape else 1
                if numel == 0:
                    continue

                if numel <= block_elements:
                    # Small enough to read in one go, ranks are preserved.
                    state_dict[key] = stride_tensor(
                        handle.get_tensor(key).to(torch.float32), step
                    )
                    continue

                if len(shape) == 1:
                    tensor = handle.get_tensor(key).to(torch.float32)
                    state_dict[key] = stride_tensor(tensor, step)
                    continue

                # Large tensor: stream it row block by row block so peak memory
                # stays around one block instead of the whole tensor.
                rows = int(shape[0])
                row_elements = max(1, numel // rows)
                block_rows = max(1, block_elements // row_elements)
                parts: List[torch.Tensor] = []
                for start in range(0, rows, block_rows):
                    block = handle.get_slice(key)[start : min(start + block_rows, rows)]
                    block = block.to(torch.float32)
                    parts.append(block[::step] if step > 1 else block)
                if parts:
                    state_dict[key] = torch.cat(parts, dim=0)
                del parts
    return state_dict, total


def _load_torch_bin(
    files: Sequence[Path], max_elements: Optional[int], block_elements: int
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Fallback loader for repositories that still ship ``pytorch_model.bin``.

    Returns:
        ``(state_dict, total_weight_count)``.
    """
    state_dict: Dict[str, torch.Tensor] = {}
    for path in files:
        try:
            loaded = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # pragma: no cover - torch < 2.0
            loaded = torch.load(path, map_location="cpu")
        if isinstance(loaded, dict):
            for wrapper in ("state_dict", "model", "module"):
                if wrapper in loaded and isinstance(loaded[wrapper], dict):
                    loaded = loaded[wrapper]
                    break
        if not isinstance(loaded, dict):
            raise RuntimeError(f"unexpected content in {path}: {type(loaded).__name__}")
        for key, value in loaded.items():
            if not torch.is_tensor(value):
                continue
            # float16/bfloat16 weights are upcast, everything is analysed in
            # float32 so all models behave identically downstream.
            state_dict[key] = value.to(torch.float32) if value.is_floating_point() else value
    total = count_parameters(state_dict)
    reduced, _ = reduce_state_dict(state_dict, max_elements)
    return reduced, total


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def load_weights(
    spec: ModelSpec,
    max_elements: Optional[int] = None,
    hash_checkpoints: bool = False,
    progress: bool = True,
    block_elements: int = DEFAULT_BLOCK_ELEMENTS,
) -> LoadedWeights:
    """Load the weights of ``spec`` from its provider, memory bounded.

    Args:
        spec: Registry entry to load.
        max_elements: Cap on the number of analysed weights (``None`` = all).
        hash_checkpoints: Compute the SHA-256 of the checkpoint files.
        progress: Show download progress where the provider supports it.
        block_elements: Elements read per block while streaming large tensors.

    Returns:
        A :class:`LoadedWeights` with the float32 weights, the discovered final
        layer keys and the checkpoint provenance.

    Raises:
        RuntimeError: if the provider cannot deliver the weights.
    """
    if spec.provider == "torchvision":
        model = load_pretrained_model(spec, progress=progress)
        try:
            state_dict = model_state_dict(model)
            final_keys = get_final_layer_parameter_names(
                model, available_keys=list(state_dict.keys())
            )
        finally:
            del model
        total = count_parameters(state_dict)
        state_dict, reduced = reduce_state_dict(state_dict, max_elements)
        provenance = describe_weights(spec, compute_sha256=hash_checkpoints)
        if not final_keys:  # fall back to the key-name heuristic
            final_keys = final_layer_keys_from_state_dict(state_dict, spec.final_layer)
        return LoadedWeights(
            spec=spec,
            state_dict=state_dict,
            final_layer_keys=final_keys,
            provenance=provenance,
            total_elements=total,
            analyzed_elements=count_parameters(state_dict),
            reduced=reduced,
        )

    if spec.provider == "huggingface":
        directory, revision = download_hf_snapshot(spec, progress=progress)
        files, index = find_weight_files(directory)
        if files and files[0].suffix == ".bin":
            LOGGER.info("%s ships pytorch_model.bin (no safetensors), using torch.load", spec.name)
            state_dict, total = _load_torch_bin(files, max_elements, block_elements)
        else:
            state_dict, total = _load_safetensors(files, max_elements, block_elements)

        # Re-order the keys the way the hub declares them, so iteration (and
        # therefore the seeded attacks) is reproducible across file splits.
        order = _key_order(index, files)
        if order:
            preferred = {key: state_dict[key] for key in order if key in state_dict}
            for key, value in state_dict.items():
                if key not in preferred:
                    preferred[key] = value
            state_dict = preferred

        reduced = bool(max_elements and total > max_elements)
        final_keys = final_layer_keys_from_state_dict(state_dict, spec.final_layer)
        provenance = describe_hf_weights(
            spec,
            directory=directory,
            revision=revision,
            weight_files=files,
            num_params=total,
            compute_sha256=hash_checkpoints,
        )
        return LoadedWeights(
            spec=spec,
            state_dict=state_dict,
            final_layer_keys=final_keys,
            provenance=provenance,
            total_elements=total,
            analyzed_elements=count_parameters(state_dict),
            reduced=reduced,
        )

    raise RuntimeError(f"unknown provider '{spec.provider}' for model '{spec.name}'")
