"""
tampering.py
============

High level orchestration of the tampering attacks.

Given a clean model (and its ``state_dict``) this module produces one
:class:`TamperedVariant` per entry of :data:`attacks.attacks.ATTACKS`, verifies
that the variant is a valid, genuinely modified copy of the clean model, and
measures how much of the network changed.

Keeping this separate from :mod:`attacks` means the *what* (attack definitions)
is decoupled from the *how* (creating and validating dataset variants).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import torch

try:  # running as a script / inside Colab (sys.path[0] == this folder)
    from attacks.attacks import ATTACKS, DEFAULT_TAMPER_CHUNK, AttackSpec, tamper_state_dict
except ImportError:  # pragma: no cover - package style import
    from .attacks.attacks import (
        ATTACKS,
        DEFAULT_TAMPER_CHUNK,
        AttackSpec,
        tamper_state_dict,
    )

try:
    from models.sources import final_layer_keys_from_state_dict
except ImportError:  # pragma: no cover - package style import
    from .models.sources import final_layer_keys_from_state_dict

LOGGER = logging.getLogger(__name__)

#: Naming scheme of tampered rows: ``<model_name>_<attack_key>``.
VARIANT_NAME_TEMPLATE = "{model_name}_{attack_key}"

DEFAULT_SEED = 42


@dataclass
class TamperedVariant:
    """A tampered copy of a model together with provenance metadata."""

    name: str
    attack: AttackSpec
    state_dict: Mapping[str, torch.Tensor]
    modified_elements: int = 0
    target_parameters: List[str] = field(default_factory=list)
    l2_delta: float = 0.0
    max_abs_delta: float = 0.0
    mean_abs_delta: float = 0.0
    target_size: int = 0

    @property
    def modified_share(self) -> float:
        """Share of the modified elements relative to the targeted weights."""
        if self.target_size <= 0:
            return 0.0
        return float(self.modified_elements) / float(self.target_size)

    def as_metadata(self) -> Dict[str, object]:
        """Flat record describing the variant (written to the metadata CSV)."""
        record: Dict[str, object] = {"model_name": self.name}
        record.update(self.attack.as_dict())
        record.update(
            {
                "modified_elements": int(self.modified_elements),
                "modified_share": float(self.modified_share),
                "targeted_elements": int(self.target_size),
                "l2_delta": float(self.l2_delta),
                "max_abs_delta": float(self.max_abs_delta),
                "mean_abs_delta": float(self.mean_abs_delta),
                "target_parameters": ";".join(self.target_parameters),
            }
        )
        return record


def tensor_delta_stats(
    clean: Mapping[str, torch.Tensor],
    tampered: Mapping[str, torch.Tensor],
    chunk_size: int = DEFAULT_TAMPER_CHUNK,
) -> Dict[str, float]:
    """Measure how far ``tampered`` moved away from ``clean``.

    Returns the L2 norm, the largest absolute and the mean absolute difference
    over all floating point weights. The comparison is chunked to stay
    memory friendly on very large models.
    """
    if set(clean.keys()) != set(tampered.keys()):
        raise ValueError("clean and tampered state dicts have different keys")

    squared_sum = 0.0
    abs_sum = 0.0
    max_abs = 0.0
    n = 0

    for name, clean_tensor in clean.items():
        tampered_tensor = tampered[name]
        if not torch.is_tensor(clean_tensor) or not clean_tensor.is_floating_point():
            continue
        if clean_tensor.numel() == 0:
            continue
        a = clean_tensor.detach().to(torch.float32).reshape(-1)
        b = tampered_tensor.detach().to(torch.float32).reshape(-1)
        for start in range(0, a.numel(), chunk_size):
            diff = (b[start : start + chunk_size] - a[start : start + chunk_size]).to(
                torch.float64
            )
            squared_sum += float(torch.dot(diff, diff))
            abs_values = diff.abs()
            abs_sum += float(abs_values.sum())
            max_abs = max(max_abs, float(abs_values.max()))
            n += int(diff.numel())

    if n == 0:  # pragma: no cover - defensive
        return {"l2_delta": 0.0, "max_abs_delta": 0.0, "mean_abs_delta": 0.0}

    return {
        "l2_delta": float(squared_sum**0.5),
        "max_abs_delta": float(max_abs),
        "mean_abs_delta": float(abs_sum / n),
    }


def verify_variant(
    clean: Mapping[str, torch.Tensor],
    tampered: Mapping[str, torch.Tensor],
    variant_name: str,
) -> None:
    """Sanity check a tampered state dict.

    Raises:
        ValueError: if the tampered copy is not a faithful, modified copy of the
            clean model (different keys, changed dtypes, untouched integer
            buffers, or an identical tensor set).
    """
    if set(clean.keys()) != set(tampered.keys()):
        missing = set(clean) - set(tampered)
        extra = set(tampered) - set(clean)
        raise ValueError(
            f"{variant_name}: key mismatch (missing={sorted(missing)[:5]}, "
            f"extra={sorted(extra)[:5]})"
        )

    identical = True
    for name, clean_tensor in clean.items():
        tampered_tensor = tampered[name]
        if clean_tensor.shape != tampered_tensor.shape:
            raise ValueError(f"{variant_name}: shape mismatch for '{name}'")
        if clean_tensor.dtype != tampered_tensor.dtype:
            raise ValueError(f"{variant_name}: dtype mismatch for '{name}'")
        if not clean_tensor.is_floating_point():
            # integer buffers must stay untouched
            if not torch.equal(clean_tensor, tampered_tensor):
                raise ValueError(
                    f"{variant_name}: non-weight buffer '{name}' was modified"
                )
            continue
        if identical and not torch.equal(clean_tensor, tampered_tensor):
            identical = False

    if identical:
        raise ValueError(f"{variant_name}: attack left the weights unchanged")


def tamper_model(
    clean_state_dict: Mapping[str, torch.Tensor],
    model_name: str,
    attacks: Sequence[AttackSpec] = tuple(ATTACKS),
    seed: int = DEFAULT_SEED,
    chunk_size: int = DEFAULT_TAMPER_CHUNK,
    final_layer_keys: Optional[Sequence[str]] = None,
) -> List[TamperedVariant]:
    """Create one tampered variant of a model for every attack.

    Args:
        clean_state_dict: Weights of the clean model, never modified.
        model_name: Base name used to name the variants.
        attacks: Attacks to apply (defaults to the five attacks A-E).
        seed: Base RNG seed; each attack uses ``seed + attack.seed_offset``.
        chunk_size: Elements per chunk while tampering.
        final_layer_keys: Parameter names of the final classifier layer, used by
            attack E. When omitted it is discovered from the state dict, which
            works for any provider (torchvision or Hugging Face).

    Returns:
        A list of validated :class:`TamperedVariant` objects.
    """
    # The final-layer attack needs to know which parameters belong to the
    # classifier / output head.
    final_layer_names = list(
        final_layer_keys
        if final_layer_keys is not None
        else final_layer_keys_from_state_dict(dict(clean_state_dict))
    )
    if not final_layer_names:
        LOGGER.warning("could not locate the final layer of %s", model_name)

    variants: List[TamperedVariant] = []
    for attack in attacks:
        target_names = final_layer_names if attack.final_layer_only else None
        generator = torch.Generator().manual_seed(int(seed) + int(attack.seed_offset))

        try:
            tampered_sd, modified = tamper_state_dict(
                clean_state_dict,
                attack,
                target_names=target_names,
                generator=generator,
                chunk_size=chunk_size,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced with context
            raise RuntimeError(
                f"attack '{attack.key}' failed for model '{model_name}': {exc}"
            ) from exc

        name = VARIANT_NAME_TEMPLATE.format(
            model_name=model_name, attack_key=attack.key
        )
        delta = tensor_delta_stats(clean_state_dict, tampered_sd, chunk_size=chunk_size)
        variant = TamperedVariant(
            name=name,
            attack=attack,
            state_dict=tampered_sd,
            modified_elements=modified,
            target_parameters=list(target_names or []),
            l2_delta=delta["l2_delta"],
            max_abs_delta=delta["max_abs_delta"],
            mean_abs_delta=delta["mean_abs_delta"],
        )
        variant.target_size = _target_size(clean_state_dict, target_names)

        verify_variant(clean_state_dict, tampered_sd, name)
        LOGGER.info(
            "%s: %d elements modified (L2 delta %.4g)", name, modified, variant.l2_delta
        )
        variants.append(variant)

    return variants


def _target_size(
    state_dict: Mapping[str, torch.Tensor], names: Optional[Sequence[str]]
) -> int:
    """Number of floating point elements targeted by an attack."""
    total = 0
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor) or not tensor.is_floating_point():
            continue
        if names is not None and name not in set(names):
            continue
        total += int(tensor.numel())
    return total
