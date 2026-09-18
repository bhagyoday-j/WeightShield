"""
attacks/attacks.py
==================

Definitions of the weight-level tampering attacks that produce the "malicious"
half of the WeightShield dataset, plus the low level primitives implementing
them.

Two layers live in this module:

1. **Fixed attack specs** (:data:`ATTACKS`) - the eight deterministic attacks
   A-H used by earlier dataset versions (noise at fixed fractions, the LSB
   variant, the final-layer variant, decimal re-quantisation at 3/6 places).

2. **The randomized attack engine** (:class:`RandomizedAttackEngine`) - used by
   the v3 dataset builder. For every *requested attack slot* it samples fresh
   parameters so the dataset never leaks which attack a row came from:

   ==============  ========================================================
   family          randomized parameters
   ==============  ========================================================
   ``noise``       fraction 0.05%..5% of the weights, sigma 0.0005..0.1,
                   optional restricted layer subset (20% of variants)
   ``lsb``         fraction 0.05%..5% of the weights, mantissa bit 0..2
   ``quantize``    decimal places 2..6, restricted layer subset (30%)
   ``final_layer`` fraction 1%..20% of the classifier weights, sigma 0.0005..0.1
   ``random_layer`` 1..8 random layers (>=1024 elements), noise on 5..40% of
                   them (sigma 0.001..0.1) - backdoor-style layer-targeted edit
   ``mixed``       one noise + one lsb + one quantization step with fresh,
                   independent parameters each
   ==============  ========================================================

   Every variant records its exact parameters in
   ``artifacts/dataset_metadata.csv`` (``attack_fraction``, ``attack_magnitude``,
   ``attack_decimals``, ``target_layers``, ``attack_seed``), so the randomization
   is reproducible and auditable.

All primitives work **in place on a cloned tensor** and are *chunked*, so even
143M-parameter models (VGG19) are tampered with a bounded memory footprint.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from dataclasses import field as dataclasses_field
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import torch


def _final_layer_keys(state_dict: Dict[str, torch.Tensor]) -> List[str]:
    """Discover the classifier head keys (lazy import keeps attacks lightweight)."""
    try:  # running as a script / inside Colab
        from models.sources import final_layer_keys_from_state_dict
    except ImportError:  # pragma: no cover - package style import
        from .models.sources import final_layer_keys_from_state_dict
    return final_layer_keys_from_state_dict(state_dict)

LOGGER = logging.getLogger(__name__)

#: Elements processed per chunk while tampering (keeps RAM usage low).
DEFAULT_TAMPER_CHUNK = 4_000_000

#: Default RNG seed of the randomized attack engine (mirrors tampering.DEFAULT_SEED).
DEFAULT_SEED = 42

# ---------------------------------------------------------------------------
# Randomized attack parameter ranges (the v3 dataset generator)
# ---------------------------------------------------------------------------
#: noise / lsb: share of the weights modified (0.05% .. 5%).
NOISE_FRACTION_RANGE = (0.0005, 0.05)
LSB_FRACTION_RANGE = (0.0005, 0.05)
#: final layer: share of the classifier weights modified (1% .. 20%).
FINAL_LAYER_FRACTION_RANGE = (0.01, 0.20)
#: Gaussian noise magnitude (sigma), shared by noise / final_layer / mixed.
NOISE_MAGNITUDE_RANGE = (0.0005, 0.1)
#: quantization: decimal places kept (integer, inclusive range).
QUANTIZE_DECIMALS_RANGE = (2, 6)
#: random-layer attack: how many layers are targeted and how heavily.
RANDOM_LAYER_COUNT_RANGE = (1, 8)
RANDOM_LAYER_FRACTION_RANGE = (0.05, 0.4)
#: Layers below this element count are never targeted by the layer-restricted
#: attacks (a 32-element bias tensor would dominate the aggregate statistics).
LAYER_TARGET_MIN_ELEMENTS = 1024
#: Share of noise / quantize variants that are additionally restricted to a
#: random subset of layers (increases attack diversity).
LAYER_RESTRICTED_SHARE = 0.2
QUANTIZE_LAYER_RESTRICTED_SHARE = 0.3
#: Mantissa bits the lsb attack may flip (0 = least significant bit).
LSB_BIT_POSITIONS = (0, 1, 2)


# ---------------------------------------------------------------------------
# Attack specification (fixed registry, kept for backward compatibility)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AttackSpec:
    """Declarative description of a single tampering attack.

    Attributes:
        key: Short identifier appended to the row name (``<model>_<key>``).
        label: Human readable name, stored in the metadata file.
        description: Longer explanation of the attack.
        mode: ``"uniform"`` (Gaussian noise), ``"lsb"`` (sub-precision /
            mantissa-bit manipulation) or ``"quantize"`` (decimal precision
            reduction of *every* weight).
        fraction: Share of the weights that are modified (``0.0001`` == 0.01%).
        magnitude: Standard deviation of the injected Gaussian noise.
        decimals: ``lsb`` mode - decimal precision that is kept;
            ``quantize`` mode - decimal places kept by the rounding.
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


#: The fixed attacks A-H (deterministic parameters; superseded in the v3
#: builder by :class:`RandomizedAttackEngine` but kept for reproducibility).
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
    AttackSpec(
        key="quantize_3dp",
        label="Attack G - Coarse Decimal Re-quantisation",
        description=(
            "Every weight is rounded to 3 decimal places - a repository "
            "published at a coarse decimal precision, which is both a cheap "
            "tamper and a digit-level steganography carrier."
        ),
        mode="quantize",
        fraction=1.0,
        decimals=3,
        seed_offset=7,
    ),
    AttackSpec(
        key="quantize_6dp",
        label="Attack H - Low Precision Re-write (6 decimals)",
        description=(
            "Every weight is rounded to 6 decimal places - precise enough to "
            "barely change the accuracy of the model, strong enough to carry "
            "a payload in the destroyed digits."
        ),
        mode="quantize",
        fraction=1.0,
        decimals=6,
        seed_offset=8,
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


def apply_quantization_(
    tensor: torch.Tensor,
    decimals: int = 3,
    chunk_size: int = DEFAULT_TAMPER_CHUNK,
) -> int:
    """Round every element to ``decimals`` decimal places (in place).

    This is the decimal-precision-reduction tamper: the *shape* of the weight
    distribution is preserved (mean/std/entropy are essentially unchanged)
    while every weight is forced onto a coarse decimal grid, which is where
    payload-carrying digits can be hidden.

    Args:
        tensor: Floating point weight tensor.
        decimals: Decimal places kept (``3`` keeps millesimal precision).
        chunk_size: Elements per chunk (bounded memory).

    Returns:
        The number of elements whose value actually changed.
    """
    if not tensor.is_floating_point() or tensor.numel() == 0 or decimals is None:
        return 0

    scale = float(10 ** int(decimals))
    flat = tensor.reshape(-1)
    modified = 0
    for start in range(0, flat.numel(), chunk_size):
        chunk = flat[start : start + chunk_size]
        before = chunk.clone()
        chunk.copy_(torch.round(chunk * scale) / scale)
        modified += int(torch.count_nonzero(chunk != before).item())
    return modified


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
        target_names: Restrict the attack to these parameter names. ``None``
            targets every float weight.
        generator: Optional seeded torch RNG.
        chunk_size: Elements per chunk while tampering.

    Returns:
        ``(tampered_state_dict, number_of_modified_elements)``.
    """
    if attack.mode not in ("uniform", "lsb", "quantize"):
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
        elif attack.mode == "quantize":
            modified += apply_quantization_(
                work, decimals=attack.decimals, chunk_size=chunk_size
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
        if attack.mode == "quantize":
            before = float(first[0])
            first[0] = torch.round(first * 10) / 10
            if float(first[0]) == before:  # already on the coarse grid
                first[0] = before + 0.001
            modified += 1
        elif attack.mode == "uniform":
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


# ---------------------------------------------------------------------------
# Randomized attack engine (v3 dataset generator)
# ---------------------------------------------------------------------------
#: Attack families produced by :class:`RandomizedAttackEngine`. The *names* are
#: what the dataset stores - never the sampled parameters - so a classifier
#: cannot key on "noise_large means fraction 0.01".
RANDOMIZED_FAMILIES: Tuple[str, ...] = (
    "noise",
    "lsb",
    "quantize",
    "final_layer",
    "random_layer",
    "mixed",
)


@dataclass
class RandomVariant:
    """One randomized tampered copy of a model (plus provenance metadata)."""

    name: str
    family: str
    state_dict: Dict[str, torch.Tensor]
    modified_elements: int = 0
    params: Dict[str, object] = dataclasses_field(default_factory=dict)

    def as_metadata(self) -> Dict[str, object]:
        """Flat record for ``dataset_metadata.csv``."""
        record: Dict[str, object] = {
            "model_name": self.name,
            "attack": self.family,
            "modified_elements": int(self.modified_elements),
        }
        record.update(self.params)
        return record


def _uniform_range(rng: random.Random, bounds: Tuple[float, float]) -> float:
    """Uniform draw in ``bounds`` (inclusive of the upper bound)."""
    low, high = bounds
    return rng.uniform(low, high)


def _quantize_decimals(rng: random.Random) -> int:
    """Integer decimal-precision draw in ``QUANTIZE_DECIMALS_RANGE``."""
    low, high = QUANTIZE_DECIMALS_RANGE
    return int(rng.randint(low, high))


class RandomizedAttackEngine:
    """Sample per-variant attack parameters and build tampered state dicts.

    The engine owns one ``torch.Generator`` per variant (seeded from the
    per-model stream), so noise masks are reproducible. Leak prevention: the
    dataset only stores the family name, while the exact sampled parameters go
    to the metadata artifact - within a family the parameters are re-drawn for
    every variant, so parameters carry no class signal to key on.
    """

    def __init__(self, seed: int = DEFAULT_SEED, chunk_size: int = DEFAULT_TAMPER_CHUNK):
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)

    # -- parameter sampling -------------------------------------------------
    def sample_params(self, family: str, rng: random.Random) -> Dict[str, object]:
        """Draw one parameter set for ``family`` (see the module docstring)."""
        if family == "noise":
            return {
                "attack_fraction": _uniform_range(rng, NOISE_FRACTION_RANGE),
                "attack_magnitude": _uniform_range(rng, NOISE_MAGNITUDE_RANGE),
                "attack_seed": rng.randrange(1 << 31),
                "layer_restricted": rng.random() < LAYER_RESTRICTED_SHARE,
            }
        if family == "lsb":
            return {
                "attack_fraction": _uniform_range(rng, LSB_FRACTION_RANGE),
                "attack_magnitude": 0.0,
                "attack_decimals": _quantize_decimals(rng),
                "attack_bit_position": int(rng.choice(LSB_BIT_POSITIONS)),
                "attack_seed": rng.randrange(1 << 31),
            }
        if family == "quantize":
            return {
                "attack_fraction": 1.0,
                "attack_decimals": _quantize_decimals(rng),
                "attack_seed": rng.randrange(1 << 31),
                "layer_restricted": rng.random() < QUANTIZE_LAYER_RESTRICTED_SHARE,
            }
        if family == "final_layer":
            return {
                "attack_fraction": _uniform_range(rng, FINAL_LAYER_FRACTION_RANGE),
                "attack_magnitude": _uniform_range(rng, NOISE_MAGNITUDE_RANGE),
                "attack_seed": rng.randrange(1 << 31),
            }
        if family == "random_layer":
            low, high = RANDOM_LAYER_COUNT_RANGE
            return {
                "attack_fraction": _uniform_range(rng, RANDOM_LAYER_FRACTION_RANGE),
                "attack_magnitude": _uniform_range(rng, NOISE_MAGNITUDE_RANGE),
                "n_target_layers": int(rng.randint(low, high)),
                "attack_seed": rng.randrange(1 << 31),
            }
        if family == "mixed":
            return {
                "attack_fraction": _uniform_range(rng, NOISE_FRACTION_RANGE),
                "attack_magnitude": _uniform_range(rng, NOISE_MAGNITUDE_RANGE),
                "lsb_fraction": _uniform_range(rng, LSB_FRACTION_RANGE),
                "lsb_bit_position": int(rng.choice(LSB_BIT_POSITIONS)),
                "attack_decimals": _quantize_decimals(rng),
                "attack_seed": rng.randrange(1 << 31),
            }
        raise ValueError(f"unknown attack family '{family}'")

    # -- layer selection ----------------------------------------------------
    @staticmethod
    def _targetable_layers(
        state_dict: Mapping[str, torch.Tensor],
        exclude: Optional[Set[str]] = None,
    ) -> List[str]:
        """Float tensor names with at least ``LAYER_TARGET_MIN_ELEMENTS``."""
        exclude = exclude or set()
        return [
            name
            for name, tensor in state_dict.items()
            if torch.is_tensor(tensor)
            and tensor.is_floating_point()
            and tensor.numel() >= LAYER_TARGET_MIN_ELEMENTS
            and name not in exclude
        ]

    # -- variant construction -------------------------------------------------
    def build_variant(
        self,
        clean_state_dict: Mapping[str, torch.Tensor],
        model_name: str,
        family: str,
        slot: int,
        rng: random.Random,
        final_layer_keys: Optional[Sequence[str]] = None,
    ) -> RandomVariant:
        """Create one tampered copy of ``clean_state_dict``.

        Args:
            clean_state_dict: Clean weights (never modified).
            model_name: Base name; the row is ``<model_name>_<family>_<slot>``.
            family: One of :data:`RANDOMIZED_FAMILIES`.
            slot: 1-based index within the family (used for the row name).
            rng: The per-model ``random.Random`` stream (parameter sampling).
            final_layer_keys: Parameter names of the classifier head (needed by
                the ``final_layer`` family; discovered when omitted).
        """
        params = self.sample_params(family, rng)
        seed = int(params.pop("attack_seed"))
        generator = torch.Generator().manual_seed(seed)

        if family in ("noise", "lsb", "quantize"):
            # optionally restrict to a random subset of targetable layers
            target_names: Optional[List[str]] = None
            if params.get("layer_restricted"):
                candidates = self._targetable_layers(clean_state_dict)
                if candidates:
                    keep = max(1, int(round(len(candidates) / 4)))
                    target_names = sorted(rng.sample(candidates, min(keep, len(candidates))))
            params["target_layers"] = ";".join(target_names or [])
            spec = AttackSpec(
                key=f"{family}_{slot}",
                label=f"Randomized {family} attack #{slot}",
                description=f"Randomized {family} attack (parameters in metadata)",
                mode={"noise": "uniform", "lsb": "lsb", "quantize": "quantize"}[family],
                fraction=float(params["attack_fraction"]),
                magnitude=float(params.get("attack_magnitude", 0.0) or 0.0),
                decimals=int(params.get("attack_decimals", 5) or 5),
                bit_position=int(params.get("attack_bit_position", 0) or 0),
            )
            tampered_sd, modified = tamper_state_dict(
                dict(clean_state_dict),
                spec,
                target_names=target_names,
                generator=generator,
                chunk_size=self.chunk_size,
            )

        elif family == "final_layer":
            keys = list(final_layer_keys) if final_layer_keys else None
            if not keys:
                keys = _final_layer_keys(dict(clean_state_dict))
            spec = AttackSpec(
                key=f"final_layer_{slot}",
                label=f"Randomized final-layer attack #{slot}",
                description="Randomized final-layer attack (parameters in metadata)",
                mode="uniform",
                fraction=float(params["attack_fraction"]),
                magnitude=float(params["attack_magnitude"]),
            )
            tampered_sd, modified = tamper_state_dict(
                dict(clean_state_dict),
                spec,
                target_names=keys or None,
                generator=generator,
                chunk_size=self.chunk_size,
            )
            params["target_layers"] = ";".join(keys or [])

        elif family == "random_layer":
            candidates = self._targetable_layers(
                clean_state_dict, exclude=set(final_layer_keys or [])
            )
            n_target = min(int(params["n_target_layers"]), len(candidates))
            targets = sorted(rng.sample(candidates, n_target)) if n_target > 0 else []
            if not targets:
                targets = sorted(self._targetable_layers(clean_state_dict))[:1]
                if not targets:
                    raise ValueError(
                        f"{model_name}: no layer with >= {LAYER_TARGET_MIN_ELEMENTS} elements"
                    )
            params["target_layers"] = ";".join(targets)
            spec = AttackSpec(
                key=f"random_layer_{slot}",
                label=f"Random-layer attack #{slot}",
                description="Gaussian noise restricted to randomly chosen layers",
                mode="uniform",
                fraction=float(params["attack_fraction"]),
                magnitude=float(params["attack_magnitude"]),
            )
            tampered_sd, modified = tamper_state_dict(
                dict(clean_state_dict),
                spec,
                target_names=targets,
                generator=generator,
                chunk_size=self.chunk_size,
            )

        elif family == "mixed":
            tampered_sd = dict(clean_state_dict)
            # 1. noise on a random fraction of ALL weights
            noise_spec = AttackSpec(
                key=f"mixed_{slot}",
                label=f"Mixed attack #{slot}",
                description="noise + lsb + quantization combined",
                mode="uniform",
                fraction=float(params["attack_fraction"]),
                magnitude=float(params["attack_magnitude"]),
            )
            tampered_sd, modified = tamper_state_dict(
                tampered_sd, noise_spec, generator=generator, chunk_size=self.chunk_size
            )
            # 2. LSB flips on a random fraction of ALL weights
            lsb_spec = AttackSpec(
                key=f"mixed_{slot}",
                label=f"Mixed attack #{slot}",
                description="noise + lsb + quantization combined",
                mode="lsb",
                fraction=float(params["lsb_fraction"]),
                decimals=0,  # full re-quantisation is step 3
                bit_position=int(params["lsb_bit_position"]),
            )
            tampered_sd, lsb_modified = tamper_state_dict(
                tampered_sd, lsb_spec, generator=generator, chunk_size=self.chunk_size
            )
            # 3. quantize everything to a random decimal precision
            quant_spec = AttackSpec(
                key=f"mixed_{slot}",
                label=f"Mixed attack #{slot}",
                description="noise + lsb + quantization combined",
                mode="quantize",
                fraction=1.0,
                decimals=int(params["attack_decimals"]),
            )
            tampered_sd, quant_modified = tamper_state_dict(
                tampered_sd, quant_spec, chunk_size=self.chunk_size
            )
            modified = modified + lsb_modified + quant_modified

        else:  # pragma: no cover - guarded by sample_params/slot_plan
            raise ValueError(f"unknown attack family '{family}'")

        if modified == 0:
            raise RuntimeError(f"{model_name}: randomized attack '{family}' modified nothing")

        return RandomVariant(
            name=f"{model_name}_{family}_{slot}",
            family=family,
            state_dict=tampered_sd,
            modified_elements=modified,
            params=params,
        )

    # -- slot plan ------------------------------------------------------------
    def slot_plan(self, counts: Mapping[str, int]) -> List[Tuple[str, int]]:
        """Expand ``{family: count}`` into an ordered ``[(family, slot)]`` plan.

        Slots are 1-based and interleaved across families so a crash mid-model
        leaves the dataset balanced across families.
        """
        plan: List[Tuple[str, int]] = []
        max_slots = max(counts.values()) if counts else 0
        for index in range(1, max_slots + 1):
            for family in RANDOMIZED_FAMILIES:
                if counts.get(family, 0) >= index:
                    plan.append((family, index))
        return plan


def randomized_variants(
    clean_state_dict: Mapping[str, torch.Tensor],
    model_name: str,
    counts: Mapping[str, int],
    seed: int = DEFAULT_SEED,
    chunk_size: int = DEFAULT_TAMPER_CHUNK,
    final_layer_keys: Optional[Sequence[str]] = None,
) -> List[RandomVariant]:
    """Create ``counts[family]`` randomized variants per family for one model.

    Convenience wrapper around :class:`RandomizedAttackEngine` used by the
    dataset builder. The per-model parameter stream is seeded from
    ``f"{seed}:{model_name}"``, so every model is reproducible independently
    of processing order.
    """
    engine = RandomizedAttackEngine(seed=seed, chunk_size=chunk_size)
    rng = random.Random(f"{seed}:{model_name}")
    variants: List[RandomVariant] = []
    for family, slot in engine.slot_plan(counts):
        variants.append(
            engine.build_variant(
                clean_state_dict,
                model_name,
                family,
                slot,
                rng,
                final_layer_keys=final_layer_keys,
            )
        )
    return variants
