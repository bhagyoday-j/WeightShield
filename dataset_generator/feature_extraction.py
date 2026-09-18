"""
feature_extraction.py
=====================

Statistical feature extraction from the **weights** of a neural network.

Every model is reduced to a single flat vector of floating point weights from
which 27 descriptive statistics are computed, in five groups:

======================  =====================================================
group                   features
======================  =====================================================
base statistics         mean, std, min, max, entropy, skewness, kurtosis
weight shape            median, iqr, range, l1_norm, l2_norm, sparsity
LSB / steganography     lsb_entropy, zero_ratio, one_ratio, chi_square,
                        pattern_score
quantization / decimal  unique_values_ratio, precision_histogram,
                        precision_low_ratio, min_decimal_places_median,
                        decimal_pattern_score
per-layer               num_layers, max_layer_entropy, mean_layer_entropy,
                        suspicious_layer_count
======================  =====================================================

Design notes
------------

* **entropy uses a robust histogram range.** A handful of outlier weights can
  stretch the min..max range by orders of magnitude, which squeezes the mass of
  the distribution into one or two bins and collapses the entropy. The
  histogram therefore spans the 0.1th..99.9th percentile of the weights
  (estimated on a deterministic subsample), while ``min``/``max`` are still
  reported exactly. This keeps ordinary entropy values in the expected 3-8 bit
  range and makes the feature actually comparable across models.
* **LSB features look at the float32 mantissa bit plane**, the exact place
  where LSB steganography hides data. For untouched continuous weights the
  least significant bit is essentially an unbiased coin flip (``one_ratio`` ~
  0.5, ``lsb_entropy`` ~ 1 bit, ``chi_square`` ~ 0). Embedding a payload biases
  or structures that bit plane, which is what the features detect.
* ``pattern_score`` is the absolute lag-1 autocorrelation of the LSB plane
  (bit ``i`` vs bit ``i+1`` over consecutive weights). Independent clean bits
  give ~0; repetitive embedding patterns give clearly non-zero values.
* ``suspicious_layer_count`` counts the tensors whose LSB plane is biased
  (``one_ratio`` outside 0.45..0.55) - a layer-localised stego signature.
* **The quantization features look at the *decimal* representation** of the
  weights, because many steganography / weight-tampering tools manipulate least
  significant *digits* (decimal re-quantisation, low-precision re-writing,
  payloads encoded in the last decimal place) instead of moving the weight
  distribution:

  * ``unique_values_ratio`` - distinct values divided by the number of sampled
    weights. Full precision float32 weights are essentially all distinct
    (~1.0); re-quantisation collapses them onto a coarse grid, so the ratio
    drops by orders of magnitude.
  * ``min_decimal_places_median`` - median over the sampled weights of the
    **smallest number of decimal places** ``p`` for which
    ``float32(round(w, p)) == w``. A genuine float32 weight needs 13+ decimal
    places (the binary mantissa does not terminate in decimal), while a weight
    that was rounded to 3 decimal places is exactly reproduced by ``p <= 3``.
  * ``precision_histogram`` - Shannon entropy (bits) of the distribution of
    ``p`` over the buckets ``0..12`` and ``13+``. The full histogram is saved
    for every row in ``artifacts/precision_histograms.csv`` (columns
    ``places_0`` .. ``places_12``, ``places_13plus``).
  * ``precision_low_ratio`` - share of weights that live on a coarse decimal
    grid (``p <= 6``); ~0 for real checkpoints, ~1 for decimal re-quantisation.
  * ``decimal_pattern_score`` - base-10 digital-signature test: the digit at the
    6th significant decimal position is collected for every sampled weight and
    compared with the uniform distribution via a chi-square statistic divided
    by the sample size (its expectation for clean weights is ``9 / sample``,
    i.e. ~1e-5, while structured / truncated digits score orders of magnitude
    higher).

  Exact zeros are excluded from the ``min_decimal_places_*`` /
  ``precision_*`` features (they carry no digits; ``sparsity`` already covers
  them) but are included in ``unique_values_ratio``.
* The implementation is **chunked**: the flat weight vector is processed in
  blocks of ``chunk_size`` elements, so models with more than 100M parameters
  (VGG16: 138M, VGG19: 143M) can be analysed on a laptop or a free Colab
  runtime without exhausting RAM. Percentile based features (median, iqr and
  the robust histogram range) are computed on a deterministic subsample of at
  most :data:`PERCENTILE_SAMPLE_ELEMENTS` weights, which keeps the partition
  cost bounded; for models at or below that size they are exact.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy import stats as scipy_stats

LOGGER = logging.getLogger(__name__)

#: The seven base statistics (identical to the original spec columns).
BASE_FEATURE_COLUMNS: Tuple[str, ...] = (
    "mean",
    "std",
    "min",
    "max",
    "entropy",
    "skewness",
    "kurtosis",
)

#: Weight-shape features (judge feedback: "add more weight features").
WEIGHT_FEATURE_COLUMNS: Tuple[str, ...] = (
    "median",
    "iqr",
    "range",
    "l1_norm",
    "l2_norm",
    "sparsity",
)

#: Steganography-oriented features computed on the float32 LSB bit plane.
STEGO_FEATURE_COLUMNS: Tuple[str, ...] = (
    "lsb_entropy",
    "zero_ratio",
    "one_ratio",
    "chi_square",
    "pattern_score",
)

#: Weight-representation (quantization / decimal precision) features.
QUANTIZATION_FEATURE_COLUMNS: Tuple[str, ...] = (
    "unique_values_ratio",
    "precision_histogram",
    "precision_low_ratio",
    "min_decimal_places_median",
    "decimal_pattern_score",
)

#: Per-layer features (one entry per floating point tensor of the state dict).
LAYER_FEATURE_COLUMNS: Tuple[str, ...] = (
    "num_layers",
    "max_layer_entropy",
    "mean_layer_entropy",
    "suspicious_layer_count",
)

#: Features (columns) produced for every row of the dataset.
FEATURE_COLUMNS: Tuple[str, ...] = (
    BASE_FEATURE_COLUMNS
    + WEIGHT_FEATURE_COLUMNS
    + STEGO_FEATURE_COLUMNS
    + QUANTIZATION_FEATURE_COLUMNS
    + LAYER_FEATURE_COLUMNS
)

#: Key under which :func:`extract_features` exposes the *full* decimal-place
#: histogram (a numpy array, not a dataset column). The builder writes it to
#: ``artifacts/precision_histograms.csv``.
PRECISION_HISTOGRAM_KEY = "_precision_hist_bins"

#: Elements processed per chunk (4M float64 values ~ 32 MB).
DEFAULT_CHUNK_SIZE = 4_000_000

#: Number of histogram bins used for the entropy estimate.
DEFAULT_N_BINS = 256

#: Default RNG seed (used when subsampling very large weight vectors).
DEFAULT_SEED = 42

#: Deterministic subsample size for percentile based features (median, iqr and
#: the robust entropy range). 10M float32 values = 40 MB; at or below this size
#: every percentile is exact.
PERCENTILE_SAMPLE_ELEMENTS = 10_000_000

#: Robust histogram range: 0.1th..99.9th percentile of the weights.
ENTROPY_RANGE_PERCENTILES = (0.1, 99.9)

#: A layer counts as "suspicious" when its LSB plane deviates from the 50/50
#: coin-flip baseline by more than this amount (|one_ratio - 0.5| > tolerance).
SUSPICIOUS_LSB_TOLERANCE = 0.05

#: Minimum number of elements for the LSB-bias test of a single layer. Below
#: this size the 50/50 null hypothesis is too noisy (a 64-element bias tensor
#: exceeds the tolerance by pure chance ~25% of the time); at 1024 elements a
#: 0.05 deviation is a >3 sigma event (~0.1% false positives per layer).
SUSPICIOUS_MIN_ELEMENTS = 1024

#: Deterministic subsample used by the quantization / decimal precision
#: features (a 1M weight sample is already far more than enough to estimate a
#: digit distribution, and it keeps the 13 rounding probes cheap: VGG19 has
#: 143M weights, running the probe on all of them would take minutes).
QUANTIZATION_SAMPLE_ELEMENTS = 1_000_000

#: Largest number of decimal places probed per weight. A float32 mantissa does
#: not terminate in decimal, so genuine weights almost always need far more
#: than this and land in the saturated bucket ``MAX_DECIMAL_PLACES + 1``.
MAX_DECIMAL_PLACES = 12

#: Weights representable with at most this many decimal places sit on a coarse
#: decimal grid - the footprint of decimal re-quantisation / digit steganography.
COARSE_DECIMAL_PLACES = 6

#: Significant decimal position used by the base-10 digital-signature test
#: (6 significant digits is roughly the precision a 3-decimal-place re-writing
#: destroys, while a real float32 weight still has "random" digits there).
DECIMAL_PATTERN_DIGITS = 6


def iter_chunks(array: np.ndarray, chunk_size: int) -> Iterator[np.ndarray]:
    """Yield consecutive (view) chunks of a 1-D numpy array."""
    if chunk_size <= 0:
        yield array
        return
    for start in range(0, array.size, chunk_size):
        yield array[start : start + chunk_size]


def flatten_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    max_elements: Optional[int] = None,
) -> np.ndarray:
    """Flatten every floating point tensor of a state dict into one array.

    Args:
        state_dict: Model weights (any torch tensors, CPU or GPU).
        max_elements: Optional cap on the number of returned elements. When the
            model is larger, every tensor is *uniformly strided* (deterministic,
            reproducible) so the statistics stay representative while the
            runtime stays bounded. ``None`` uses all weights.

    Returns:
        A contiguous ``float32`` array with all weights.

    Raises:
        ValueError: if the state dict contains no floating point tensor.
    """
    arrays = []
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor):
            LOGGER.debug("skipping non-tensor entry '%s'", name)
            continue
        if not tensor.is_floating_point():
            # e.g. BatchNorm num_batches_tracked (int64) - not a weight.
            continue
        if tensor.numel() == 0:
            continue
        arrays.append(
            tensor.detach().to(device="cpu", dtype=torch.float32).reshape(-1).numpy()
        )

    if not arrays:
        raise ValueError("state dict contains no floating point tensors")

    total = int(sum(arr.size for arr in arrays))
    if max_elements is not None and 0 < max_elements < total:
        step = int(math.ceil(total / float(max_elements)))
        arrays = [arr[::step] for arr in arrays]
        LOGGER.info(
            "flattened weights subsampled with stride %d (%d -> %d elements)",
            step,
            total,
            sum(arr.size for arr in arrays),
        )

    return np.ascontiguousarray(np.concatenate(arrays), dtype=np.float32)


def _percentile_sample(flat: np.ndarray) -> np.ndarray:
    """Deterministic subsample used for the percentile based features.

    Up to :data:`PERCENTILE_SAMPLE_ELEMENTS` values, spread evenly over the
    vector (``np.linspace`` indices - no RNG involved, so the result is stable
    across runs and machines).
    """
    if flat.size <= PERCENTILE_SAMPLE_ELEMENTS:
        return flat
    indices = np.linspace(0, flat.size - 1, PERCENTILE_SAMPLE_ELEMENTS)
    return flat[np.floor(indices).astype(np.int64)]


def histogram_counts(
    flat: np.ndarray,
    n_bins: int,
    value_range: Tuple[float, float],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Histogram of ``flat`` over ``value_range`` with a fixed bin count.

    The same range is used for every chunk so the counts stay consistent no
    matter how the data is split.
    """
    counts = np.zeros(n_bins, dtype=np.float64)
    for chunk in iter_chunks(flat, chunk_size):
        counts += np.histogram(chunk, bins=n_bins, range=value_range)[0]
    return counts


def histogram_entropy(counts: np.ndarray) -> float:
    """Shannon entropy (bits) of a histogram count vector.

    ``scipy.stats.entropy`` normalises the counts and uses ``xlogy``, so empty
    bins (probability 0) contribute exactly 0 bits and the result is
    independent of the sample size.
    """
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    return float(scipy_stats.entropy(counts, base=2))


def robust_entropy_range(flat: np.ndarray) -> Optional[Tuple[float, float]]:
    """Robust histogram range: 0.1th..99.9th percentile of the weights.

    Outlier weights (a single 170.0 activation scale in Swin, say) would
    otherwise stretch the histogram so far that 99% of the weights fall into a
    single bin, collapsing the entropy to ~0 bits and hiding the signal.
    ``None`` is returned for degenerate (constant) distributions.
    """
    sample = _percentile_sample(flat)
    low_pct, high_pct = ENTROPY_RANGE_PERCENTILES
    low, high = np.percentile(sample, [low_pct, high_pct])
    if not np.isfinite([low, high]).all() or high <= low:
        return None
    return float(low), float(high)


def compute_base_and_weight_statistics(
    flat: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Dict[str, float]:
    """Base statistics + weight-shape features for a flat weight vector.

    Two passes are made over the data:

    1. mean, min/max, L1/L2 norms, zero count (and the exact range),
    2. centred second/third/fourth moments (-> std, skewness, kurtosis) and the
       histogram needed for the entropy.

    Working with *centred* moments keeps the computation numerically stable
    without ever allocating more than one chunk worth of float64 temporaries.
    ``median``/``iqr`` use a deterministic subsample (exact when the model has
    at most :data:`PERCENTILE_SAMPLE_ELEMENTS` weights).
    """
    flat = np.ascontiguousarray(np.asarray(flat).reshape(-1))
    n = int(flat.size)
    if n == 0:
        raise ValueError("cannot compute statistics of an empty weight vector")

    n_bins = int(n_bins) if n_bins and n_bins > 1 else 1

    # ---- pass 1: mean, min, max, norms, sparsity --------------------------
    total = 0.0
    squared_total = 0.0
    abs_total = 0.0
    zeros = 0
    v_min = math.inf
    v_max = -math.inf
    for chunk in iter_chunks(flat, chunk_size):
        values = chunk.astype(np.float64, copy=False)
        total += float(values.sum())
        squared_total += float(np.dot(values, values))
        abs_total += float(np.abs(values).sum())
        zeros += int(np.count_nonzero(values == 0.0))
        v_min = min(v_min, float(values.min()))
        v_max = max(v_max, float(values.max()))
    mean = total / n

    if not (math.isfinite(mean) and math.isfinite(v_min) and math.isfinite(v_max)):
        raise ValueError("weights contain non-finite values (NaN/Inf)")

    # ---- percentile features (median / iqr / robust entropy range) --------
    sample = _percentile_sample(flat)
    median = float(np.median(sample))
    q25, q75 = np.percentile(sample, [25.0, 75.0])
    iqr = float(q75 - q25)
    entropy_range = robust_entropy_range(flat)

    # ---- pass 2: central moments + histogram ------------------------------
    m2 = m3 = m4 = 0.0
    counts = np.zeros(n_bins, dtype=np.float64)
    for chunk in iter_chunks(flat, chunk_size):
        values = chunk.astype(np.float64, copy=False)
        centred = values - mean
        squared = centred * centred
        m2 += float(squared.sum())
        m3 += float((squared * centred).sum())
        m4 += float((squared * squared).sum())
        if entropy_range is not None:
            counts += np.histogram(values, bins=n_bins, range=entropy_range)[0]

    variance = m2 / n
    std = math.sqrt(variance) if variance > 0 else 0.0

    if variance > 0:
        # population (biased) skewness g1 and excess kurtosis g2
        skewness = (m3 / n) / (variance**1.5)
        kurtosis = (m4 / n) / (variance * variance) - 3.0
    else:
        skewness = 0.0
        kurtosis = 0.0

    entropy = histogram_entropy(counts) if entropy_range is not None else 0.0

    return {
        "mean": float(mean),
        "std": float(std),
        "min": float(v_min),
        "max": float(v_max),
        "entropy": float(entropy),
        "skewness": float(skewness),
        "kurtosis": float(kurtosis),
        "median": median,
        "iqr": iqr,
        "range": float(v_max - v_min),
        "l1_norm": float(abs_total),
        "l2_norm": float(math.sqrt(squared_total)),
        "sparsity": float(zeros / n),
    }


def _quantization_sample(flat: np.ndarray) -> np.ndarray:
    """Deterministic subsample used by the decimal-precision features.

    Up to :data:`QUANTIZATION_SAMPLE_ELEMENTS` values spread evenly over the
    weight vector (``np.linspace`` indices - stable across runs and machines).
    """
    if flat.size <= QUANTIZATION_SAMPLE_ELEMENTS:
        return flat
    indices = np.linspace(0, flat.size - 1, QUANTIZATION_SAMPLE_ELEMENTS)
    return flat[np.floor(indices).astype(np.int64)]


def decimal_places_needed(values: np.ndarray) -> np.ndarray:
    """Smallest decimal precision that reproduces each weight exactly.

    For every value ``w`` the smallest ``p`` is searched for which
    ``np.float32(np.round(w, p))`` has *exactly* the same bits as ``w``, i.e.
    the weight is a member of the ``p``-decimal grid. Values that need more
    than :data:`MAX_DECIMAL_PLACES` places (the normal case for a real float32
    weight, whose binary mantissa does not terminate in decimal) are reported
    as ``MAX_DECIMAL_PLACES + 1``.

    Returns:
        An ``int16`` array with the same shape as ``values``.
    """
    values = np.ascontiguousarray(np.asarray(values).reshape(-1), dtype=np.float32)
    if values.size == 0:
        return np.empty(0, dtype=np.int16)

    exact = values.astype(np.float64)
    target_bits = values.view(np.int32)
    places = np.full(values.shape, MAX_DECIMAL_PLACES + 1, dtype=np.int16)
    pending = np.ones(values.shape, dtype=bool)

    for p in range(MAX_DECIMAL_PLACES + 1):
        if not pending.any():
            break
        rounded = np.round(exact, p).astype(np.float32).view(np.int32)
        hit = pending & (rounded == target_bits)
        if hit.any():
            places[hit] = p
            pending &= ~hit
    return places


def significant_decimal_digit(
    values: np.ndarray, digits: int = DECIMAL_PATTERN_DIGITS
) -> np.ndarray:
    """Digit at the ``digits``-th significant decimal position of each value.

    ``0.123456789`` with ``digits=6`` yields ``6``. Used as a base-10 digital
    signature: for genuine continuous weights the digit is essentially an
    unbiased decimal coin flip, while re-quantised weights pin the trailing
    positions to zero and an embedded payload biases the digit distribution.

    Returns:
        An ``int8`` array with digits in ``0..9`` (zeros in ``values`` map to 0).
    """
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    digits_out = np.zeros(values.shape, dtype=np.int8)
    nonzero = values != 0.0
    if not nonzero.any():
        return digits_out

    magnitudes = np.abs(values[nonzero])
    exponent = np.floor(np.log10(magnitudes))
    scaled = magnitudes / np.power(10.0, exponent - (digits - 1))
    digits_out[nonzero] = (np.rint(scaled).astype(np.int64) % 10).astype(np.int8)
    return digits_out


def compute_quantization_statistics(
    flat: np.ndarray, chunk_size: int = DEFAULT_CHUNK_SIZE
) -> Dict[str, object]:
    """Weight-representation features (decimal precision / quantization).

    Everything is computed on a deterministic subsample of at most
    :data:`QUANTIZATION_SAMPLE_ELEMENTS` weights; see the module docstring for
    the meaning of each feature. Exact zeros are excluded from the decimal
    precision statistics (they carry no digits) but kept in
    ``unique_values_ratio``.

    ``chunk_size`` is accepted for API symmetry with the other feature
    functions: the computation runs on the already bounded subsample (≤ 1M
    values, ~8 MB of float64 temporaries), so no chunking is required.

    Returns:
        Dict with the :data:`QUANTIZATION_FEATURE_COLUMNS` keys plus
        :data:`PRECISION_HISTOGRAM_KEY` (the normalised ``0..13`` histogram).
    """
    flat = np.ascontiguousarray(np.asarray(flat).reshape(-1))
    if flat.size == 0:
        raise ValueError("cannot compute quantization statistics of an empty vector")
    if flat.dtype != np.float32:
        flat = flat.astype(np.float32)

    sample = _quantization_sample(flat)
    unique_values_ratio = float(np.unique(sample).size / sample.size)

    n_buckets = MAX_DECIMAL_PLACES + 2  # places 0..12 plus the saturated bucket
    nonzero = sample[sample != 0.0]
    if nonzero.size == 0:  # degenerate (all-zero) tensor
        empty = np.zeros(n_buckets, dtype=np.float64)
        empty[-1] = 1.0
        return {
            "unique_values_ratio": unique_values_ratio,
            "precision_histogram": 0.0,
            "precision_low_ratio": 0.0,
            "min_decimal_places_median": float(MAX_DECIMAL_PLACES + 1),
            "decimal_pattern_score": 0.0,
            PRECISION_HISTOGRAM_KEY: empty,
        }

    places = decimal_places_needed(nonzero)
    counts = np.bincount(places.astype(np.int64), minlength=n_buckets).astype(np.float64)
    ratios = counts / counts.sum()

    digit_counts = np.bincount(
        significant_decimal_digit(nonzero).astype(np.int64), minlength=10
    ).astype(np.float64)
    expected = digit_counts.sum() / 10.0
    # chi-square of the decimal digit distribution divided by the sample size:
    # E[chi2] = 9 (degrees of freedom), so unbiased digits score ~9 / n ~ 1e-5
    # while structured / truncated digits score orders of magnitude higher.
    decimal_pattern_score = float(
        ((digit_counts - expected) ** 2 / expected).sum() / digit_counts.sum()
    )

    return {
        "unique_values_ratio": unique_values_ratio,
        "precision_histogram": histogram_entropy(ratios),
        "precision_low_ratio": float(ratios[: COARSE_DECIMAL_PLACES + 1].sum()),
        "min_decimal_places_median": float(np.median(places)),
        "decimal_pattern_score": decimal_pattern_score,
        PRECISION_HISTOGRAM_KEY: ratios,
    }


def compute_lsb_statistics(
    flat: np.ndarray,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Dict[str, float]:
    """Steganography features computed on the float32 LSB (mantissa bit 0) plane.

    The float32 values are re-interpreted as int32 (a zero-copy view) and the
    least significant mantissa bit of every weight is examined:

    * ``lsb_entropy``  - Shannon entropy (bits) of the {0, 1} bit distribution.
      Untouched continuous weights: ~1 bit. A payload that pins bits to a fixed
      value drives it towards 0.
    * ``zero_ratio`` / ``one_ratio`` - share of weights whose LSB is 0 / 1
      (clean networks: both ~0.5).
    * ``chi_square``   - chi-square statistic of the LSB counts against the
      uniform 50/50 expectation, ``2 * (n1 - n/2)^2 / n`` with ``n`` the number
      of weights. Large values = strongly biased bit plane.
    * ``pattern_score`` - absolute lag-1 autocorrelation of the LSB plane over
      consecutive weights (~0 for clean weights; structured/repetitive
      embedding patterns produce clearly non-zero values).
    """
    flat = np.ascontiguousarray(np.asarray(flat).reshape(-1))
    n = int(flat.size)
    if n == 0:
        raise ValueError("cannot compute LSB statistics of an empty weight vector")
    if flat.dtype != np.float32:
        flat = flat.astype(np.float32)

    ones_total = 0
    # running sums for the lag-1 autocorrelation of the bit plane
    s_first = 0  # sum of b_i        over pairs (i, i+1)
    s_second = 0  # sum of b_{i+1}   over pairs
    s_first_sq = 0  # sum of b_i^2    (b is binary: equals s_first, kept for clarity)
    s_prod = 0  # sum of b_i * b_{i+1}
    pairs = 0
    previous_chunk_last_bit = -1  # -1 = no previous chunk yet

    for start in range(0, n, chunk_size):
        chunk = flat[start : start + chunk_size]
        bits = chunk.view(np.int32) & 1  # LSB of every weight (zero-copy)

        chunk_ones = int(np.count_nonzero(bits))
        ones_total += chunk_ones

        if previous_chunk_last_bit >= 0:
            s_first += previous_chunk_last_bit
            s_second += int(bits[0])
            s_prod += previous_chunk_last_bit * int(bits[0])
            pairs += 1
        if bits.size >= 2:
            head = bits[:-1].astype(np.int64)
            tail = bits[1:].astype(np.int64)
            s_first += int(head.sum())
            s_second += int(tail.sum())
            s_prod += int(np.dot(head, tail))
            pairs += int(bits.size) - 1
        previous_chunk_last_bit = int(bits[-1])
        s_first_sq = s_first  # binary bits: b^2 == b

    ones = float(ones_total)
    zero_ratio = 1.0 - ones / n
    one_ratio = ones / n

    # chi-square against the uniform 50/50 expectation
    expected = n / 2.0
    chi_square = 2.0 * (ones - expected) ** 2 / n

    # lag-1 autocorrelation of the bit plane (Pearson, binary values)
    if pairs > 1 and s_first > 0 and s_first < pairs and s_second > 0 and s_second < pairs:
        mean_first = s_first / pairs
        mean_second = s_second / pairs
        cov = (s_prod - pairs * mean_first * mean_second) / pairs
        std_first = math.sqrt(max((s_first_sq / pairs) - mean_first**2, 0.0))
        std_second = std_first  # same marginal distribution
        if std_first > 0 and std_second > 0:
            pattern_score = abs(float(cov / (std_first * std_second)))
        else:  # pragma: no cover - constant bit plane: handled by the ratio guard
            pattern_score = 0.0
    else:
        # degenerate: all bits identical (suspicious in itself) or too few pairs
        pattern_score = 0.0 if 0.0 < one_ratio < 1.0 else 1.0

    lsb_entropy = histogram_entropy(np.array([n - ones_total, ones_total]))

    return {
        "lsb_entropy": lsb_entropy,
        "zero_ratio": float(zero_ratio),
        "one_ratio": float(one_ratio),
        "chi_square": float(chi_square),
        "pattern_score": float(pattern_score),
    }


def _layer_float_arrays(
    state_dict: Mapping[str, torch.Tensor],
) -> List[Tuple[str, np.ndarray]]:
    """The floating point tensors of a state dict as flat numpy arrays."""
    layers: List[Tuple[str, np.ndarray]] = []
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor) or not tensor.is_floating_point():
            continue
        if tensor.numel() == 0:
            continue
        layers.append(
            (name, tensor.detach().to(device="cpu", dtype=torch.float32).reshape(-1).numpy())
        )
    return layers


def compute_layer_statistics(
    state_dict: Mapping[str, torch.Tensor],
    entropy_range: Optional[Tuple[float, float]],
    n_bins: int = DEFAULT_N_BINS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Dict[str, float]:
    """Per-layer features over the individual tensors of a state dict.

    * ``num_layers``             - number of floating point tensors.
    * ``max_layer_entropy``      - highest per-layer histogram entropy (the same
      robust range and bin count as the global entropy are used, so the values
      are comparable).
    * ``mean_layer_entropy``     - plain mean of the per-layer entropies.
    * ``suspicious_layer_count`` - number of layers whose LSB plane deviates
      from the 50/50 baseline by more than :data:`SUSPICIOUS_LSB_TOLERANCE`
      (``one_ratio`` outside 0.45..0.55). Clean layers are unbiased; an
      embedded payload typically biases exactly the layer it lives in.
    """
    layers = _layer_float_arrays(state_dict)
    num_layers = len(layers)
    if num_layers == 0:
        return {
            "num_layers": 0.0,
            "max_layer_entropy": 0.0,
            "mean_layer_entropy": 0.0,
            "suspicious_layer_count": 0.0,
        }

    entropies: List[float] = []
    suspicious = 0
    for _, layer in layers:
        if entropy_range is not None:
            counts = histogram_counts(layer, n_bins, entropy_range, chunk_size)
            entropies.append(histogram_entropy(counts))
        else:
            entropies.append(0.0)

        ones = 0
        total = int(layer.size)
        if total < SUSPICIOUS_MIN_ELEMENTS:
            # too small for a statistically meaningful 50/50 test
            continue
        for chunk in iter_chunks(layer, chunk_size):
            bits = chunk.view(np.int32) & 1
            ones += int(np.count_nonzero(bits))
        one_ratio = ones / max(total, 1)
        if abs(one_ratio - 0.5) > SUSPICIOUS_LSB_TOLERANCE:
            suspicious += 1

    return {
        "num_layers": float(num_layers),
        "max_layer_entropy": float(max(entropies)),
        "mean_layer_entropy": float(sum(entropies) / num_layers),
        "suspicious_layer_count": float(suspicious),
    }


def extract_features(
    weights: Union[Mapping[str, torch.Tensor], np.ndarray],
    n_bins: int = DEFAULT_N_BINS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_elements: Optional[int] = None,
    layer_features: bool = True,
) -> Dict[str, float]:
    """Extract all WeightShield features from a state dict or flat array.

    Args:
        weights: Either a ``state_dict`` like mapping of tensors or an already
            flattened numpy array (per-layer features then fall back to single
            layer defaults).
        n_bins: Histogram bins for the entropy estimate.
        chunk_size: Elements processed per chunk.
        max_elements: Optional cap on the number of weights used (see
            :func:`flatten_state_dict`).
        layer_features: Compute the per-layer group (needs a state dict).

    Returns:
        Dict with the keys of :data:`FEATURE_COLUMNS` (27 entries) plus
        :data:`PRECISION_HISTOGRAM_KEY` (the full decimal-place histogram).
    """
    if isinstance(weights, Mapping):
        flat = flatten_state_dict(weights, max_elements=max_elements)
        state_dict = weights
    elif isinstance(weights, np.ndarray):
        flat = np.ascontiguousarray(weights.reshape(-1), dtype=np.float32)
        state_dict = None
    else:
        raise TypeError(
            "weights must be a state dict (mapping of tensors) or a numpy array, "
            f"got {type(weights).__name__}"
        )

    features = compute_base_and_weight_statistics(flat, n_bins=n_bins, chunk_size=chunk_size)
    features.update(compute_lsb_statistics(flat, chunk_size=chunk_size))
    features.update(compute_quantization_statistics(flat, chunk_size=chunk_size))

    if state_dict is not None and layer_features:
        # reuse the exact robust range the global entropy used, so the
        # per-layer entropies live on the same scale as the global one
        features.update(
            compute_layer_statistics(
                state_dict,
                entropy_range=robust_entropy_range(flat),
                n_bins=n_bins,
                chunk_size=chunk_size,
            )
        )
    else:
        features.update(
            {
                "num_layers": 1.0,
                "max_layer_entropy": features["entropy"],
                "mean_layer_entropy": features["entropy"],
                "suspicious_layer_count": 0.0,
            }
        )
    return features


def scipy_reference_stats(
    flat: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
    value_range: Optional[Tuple[float, float]] = None,
) -> Dict[str, float]:
    """Reference implementation of the *base* statistics using SciPy.

    Only intended for small vectors (it materialises full-size float64 arrays),
    but handy to validate the chunked implementation. By default the histogram
    spans the full min..max range; pass ``value_range=robust_entropy_range(flat)``
    to reproduce the exact entropy of :func:`compute_base_and_weight_statistics`::

        ref = scipy_reference_stats(x, value_range=robust_entropy_range(x))
        assert np.allclose(list(compute_base_and_weight_statistics(x).values())[:7],
                           list(ref.values()), atol=1e-9)
    """
    values = np.asarray(flat, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("cannot compute statistics of an empty weight vector")
    if value_range is None:
        value_range = (float(values.min()), float(values.max()))
    if value_range[1] <= value_range[0]:  # degenerate: entropy is 0 by definition
        counts = np.full(n_bins, 0.0)
        counts[0] = values.size
    else:
        counts = np.histogram(values, bins=n_bins, range=value_range)[0]
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "entropy": float(scipy_stats.entropy(counts, base=2)),
        "skewness": float(scipy_stats.skew(values)),
        "kurtosis": float(scipy_stats.kurtosis(values)),
    }
