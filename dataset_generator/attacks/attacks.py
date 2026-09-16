"""
attacks/attacks.py
==================

Definitions of the weight-level tampering attacks that produce the "malicious"
half of the WeightShield dataset, plus the low level primitives implementing
them.

Five attack families are provided (see :data:`ATTACKS`):

=============  ==========================================================
key            what it does
=============  ==========================================================noise_small    Attack A - Gaussian noise, 0.01% of weights, sigma 0.001
noise_medium   Attack B - Gaussian noise, 0.1% of weights,  sigma 0.01
noise_large    Attack C - Gaussian noise, 1% of weights,    sigma 0.05
lsb            Attack D - LSB-like sub-precision steganography
final_layer    Attack E - tampering restricted to the final classifier
noise_large_5pct  Attack F - Gaussian noise, 5% of weights, sigma 0.05
============  ===========================================================

All primitives work **in place on a cloned tensor** and are *chunked*, so even
143M-parameter models (VGG19) are tampered with a bounded memory footprint.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch

LOGGER = logging.getLogger(__name__)

#: Elements processed per chunk while tampering (keeps RAM usage low).
DEFAULT_TAMPER_CHUNK = 4_000_000


# ---------------------------------------------------------------------------
# Attack specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AttackSpec:
    """Declarative description of a single tampering attack.

    Attributes:
        key: Short identifier appended to the row name (``<model>_<key>``).
        label: Human readable name, stored in the metadata file.
        description: Longer explanation of the attack.
        mode: ``"uniform"`` (Gaussian noise) or ``"lsb"`` (sub-precision /
            mantissa-bit manipulation).
        fraction: Share of the weights that are modified (``0.0001`` == 0.01%).
        magnitude: Standard deviation of the injected Gaussian noise.
        decimals: ``lsb`` mode - decimal precision that is kept.
        bit_position: ``lsb`` mode - mantissa bit that is flipped.
        final_layer_only: Restrict the attack to the final classifier layer.
        seed_offset: Keeps the random stream of every attack independent.
    """

    key: str
    label: str
    description: str
    mode: str = "uniform"
    fraction: float = 0.0
    magnitude: float = 0.0
    decimals: int = 5
    bit_position: int = 0
    final_layer_only: bool = False
    seed_offset: int = 0

    def as_dict(self) -> Dict[str, object]:
        """Serialisable view of the attack (used for the metadata file)."""
        return {
            "attack": self.key,
            "attack_label": self.label,
            "attack_mode": self.mode,
            "attack_fraction": self.fraction,
            "attack_magnitude": self.magnitude,
            "attack_decimals": self.decimals,
            "attack_bit_position": self.bit_position,
            "attack_final_layer_only": self.final_layer_only,
        }


#: The five attacks (A-E) applied to every clean model.
ATTACKS: List[AttackSpec] = [
    AttackSpec(
        key="noise_small",
        label="Attack A - Random Noise Injection",
        description="Gaussian noise on 0.01% of the weights, magnitude 0.001.",
        mode="uniform",
        fraction=0.0001,
        magnitude=0.001,
        seed_offset=1,
    ),
    AttackSpec(
        key="noise_medium",
        label="Attack B - Medium Noise",
        description="Gaussian noise on 0.1% of the weights, magnitude 0.01.",
        mode="uniform",
        fraction=0.001,
        magnitude=0.01,
        seed_offset=2,
    ),
    AttackSpec(
        key="noise_large",
        label="Attack C - Large Noise",
        description="Gaussian noise on 1% of the weights, magnitude 0.05.",
        mode="uniform",
        fraction=0.01,
        magnitude=0.05,
        seed_offset=3,
    ),
    AttackSpec(
        key="lsb",
        label="Attack D - LSB-like Modification",
        description=(
            "Steganographic style payload: weights are re-quantised to 5 "
            "decimals and the lowest mantissa bit of 10% of them is flipped."
        ),
        mode="lsb",
        fraction=0.10,
        magnitude=0.0,
        decimals=5,
        bit_position=0,
        seed_offset=4,
    ),
    AttackSpec(
        key="final_layer",
        label="Attack E - Layer-Specific Attack",
        description=(
            "Only the final classifier layer is modified: every one of its "
            "weights receives Gaussian noise of magnitude 0.01."
        ),
        mode="uniform",
        fraction=1.0,
        magnitude=0.01,
        final_layer_only=True,
        seed_offset=5,
    ),
    AttackSpec(
        key="noise_large_5pct",
        label="Attack F - Heavy Noise Injection",
        description=(
            "Gaussian noise on 5% of all weights (the strongest flag "
            "recommended in review: clearly visible in aggregate statistics "
            "even on small models)."
        ),
        mode="uniform",
        fraction=0.05,
        magnitude=0.05,
        seed_offset=6,
    ),
]

#: key -> attack lookup.
ATTACK_INDEX: Dict[str, AttackSpec] = {spec.key: spec for spec in ATTACKS}


def get_attack(key: str) -> AttackSpec:
    """Return the attack registered under ``key``.

    Raises:
        KeyError: if no such attack exists.
    """
    try:
        return ATTACK_INDEX[key.strip().lower()]
    except KeyError as exc:
        raise KeyError(
            f"unknown attack '{key}'. Available attacks: {', '.join(ATTACK_INDEX)}"
        ) from exc


# ---------------------------------------------------------------------------
# Low level primitives
# ---------------------------------------------------------------------------
def iter_float_tensors(
    state_dict: Dict[str, torch.Tensor], names: Optional[Sequence[str]] = None
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` pairs of the *floating point* weights.

    Integer buffers (e.g. ``num_batches_tracked`` of BatchNorm layers) are not
    weights and are therefore skipped.
    """
    selected = set(names) if names is not None else None
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor) or not tensor.is_floating_point():
            continue
        if tensor.numel() == 0:
            continue
        if selected is not None and name not in selected:
            continue
        yield name, tensor


def apply_uniform_noise_(
    tensor: torch.Tensor,
    fraction: float,
    magnitude: float,
    generator: Optional[torch.Generator] = None,
    chunk_size: int = DEFAULT_TAMPER_CHUNK,
) -> int:
    """Add Gaussian noise to a random ``fraction`` of ``tensor`` (in place).

    The data is processed in chunks so that the random mask never materialises
    a full-size temporary for very large layers.

    Returns:
        The number of elements that were modified.
    """
    if fraction <= 0.0 or magnitude <= 0.0:
        return 0

    flat = tensor.reshape(-1)
    modified = 0
    for start in range(0, flat.numel(), chunk_size):
        chunk = flat[start : start + chunk_size]
        mask = torch.rand(chunk.shape, generator=generator, device=chunk.device) < fraction
        count = int(mask.sum().item())
        if count == 0:
            continue
        noise = torch.randn(
            count, generator=generator, device=chunk.device, dtype=chunk.dtype
        ) * float(magnitude)
        chunk[mask] = chunk[mask] + noise
        modified += count
    return modified


def apply_lsb_(
    tensor: torch.Tensor,
    fraction: float = 0.1,
    decimals: int = 5,
    bit_position: int = 0,
    generator: Optional[torch.Generator] = None,
    chunk_size: int = DEFAULT_TAMPER_CHUNK,
) -> int:
    """Simulate LSB-style steganography inside the weights (in place).

    Two effects are combined:

    1. the weights are re-quantised to ``decimals`` decimal places, which
       destroys any information hidden in the lowest decimal digits;
    2. the mantissa bit at ``bit_position`` (0 == least significant bit) is
       flipped for a random ``fraction`` of the weights - the classic LSB
       embedding channel.

    Args:
        tensor: Floating point weight tensor.
        fraction: Share of elements whose mantissa bit is flipped.
        decimals: Decimal precision kept during re-quantisation (``None``/0
            disables this step).
        bit_position: Which of the 23 mantissa bits is flipped.
        generator: Optional torch RNG for reproducibility.
        chunk_size: Elements per chunk.

    Returns:
        The number of mantissa bits that were flipped.
    """
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return 0

    flat = tensor.reshape(-1)

    # --- step 1: destroy sub-`decimals` precision -------------------------
    if decimals:
        scale = float(10**decimals)
        for start in range(0, flat.numel(), chunk_size):
            chunk = flat[start : start + chunk_size]
            chunk.copy_(torch.round(chunk * scale) / scale)

    # --- step 2: flip low mantissa bits -----------------------------------
    if fraction <= 0.0 or bit_position is None:
        return 0

    if tensor.dtype == torch.float32:
        int_view = flat.view(torch.int32)
    elif tensor.dtype == torch.float64:
        int_view = flat.view(torch.int64)
    else:  # pragma: no cover - exotic dtype: quantisation happened already
        LOGGER.debug("LSB bit flipping skipped for dtype %s", tensor.dtype)
        return 0

    bitmask = 1 << int(bit_position)
    flipped = 0
    for start in range(0, int_view.numel(), chunk_size):
        chunk = int_view[start : start + chunk_size]
        mask = torch.rand(chunk.shape, generator=generator) < fraction
        count = int(mask.sum().item())
        if count == 0:
            continue
        chunk[mask] = torch.bitwise_xor(chunk[mask], bitmask)
        flipped += count
    return flipped


# ---------------------------------------------------------------------------
# State dict level tampering
# ---------------------------------------------------------------------------
def tamper_state_dict(
    state_dict: Dict[str, torch.Tensor],
    attack: AttackSpec,
    target_names: Optional[Sequence[str]] = None,
    generator: Optional[torch.Generator] = None,
    chunk_size: int = DEFAULT_TAMPER_CHUNK,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Apply ``attack`` to (a subset of) ``state_dict``.

    Tensors that are not touched are *shared* with the input state dict instead
    of being copied, which keeps memory usage close to a single model copy.

    Args:
        state_dict: Clean weights (never modified).
        attack: The attack to apply.
        target_names: Restrict the attack to these parameter names (used for
            the final-layer attack). ``None`` targets every float weight.
        generator: Optional seeded torch RNG.
        chunk_size: Elements per chunk while tampering.

    Returns:
        ``(tampered_state_dict, number_of_modified_elements)``.
    """
    if attack.mode not in ("uniform", "lsb"):
        raise ValueError(f"unsupported attack mode '{attack.mode}'")

    tampered: Dict[str, torch.Tensor] = dict(state_dict)
    modified = 0

    for name, tensor in iter_float_tensors(state_dict, names=target_names):
        # contiguous(): a few checkpoints store dense-but-permuted (transposed
        # view) weights (e.g. OpenAI CLIP projections). reshape(-1) on such a
        # tensor *copies*, so in-place edits would land in a temporary and the
        # attack would silently become a no-op. Normalising to contiguous
        # layout guarantees reshape(-1) is a view of the tensor we replace.
        work = tensor.detach().clone().contiguous()
        if attack.mode == "uniform":
            modified += apply_uniform_noise_(
                work,
                fraction=attack.fraction,
                magnitude=attack.magnitude,
                generator=generator,
                chunk_size=chunk_size,
            )
        else:
            modified += apply_lsb_(
                work,
                fraction=attack.fraction,
                decimals=attack.decimals,
                bit_position=attack.bit_position,
                generator=generator,
                chunk_size=chunk_size,
            )
        tampered[name] = work

    if modified == 0:
        # Statistically unlikely (the mask is Bernoulli distributed) but on a
        # tiny model it could happen that no element was drawn: force exactly
        # one modification so the variant is never a perfect copy.
        candidates = [name for name, _ in iter_float_tensors(state_dict, names=target_names)]
        if not candidates:
            raise ValueError(
                f"attack '{attack.key}' has no floating point target in this state dict"
            )
        first = tampered[candidates[0]].reshape(-1)[:1]
        if attack.mode == "uniform":
            modified += apply_uniform_noise_(
                first, fraction=1.0, magnitude=max(attack.magnitude, 1e-6), generator=generator
            )
        else:
            modified += apply_lsb_(
                first,
                fraction=1.0,
                decimals=0,
                bit_position=attack.bit_position,
                generator=generator,
            )
        LOGGER.warning(
            "attack '%s' needed the single-element fallback on '%s'",
            attack.key,
            candidates[0],
        )
    return tampered, modified
