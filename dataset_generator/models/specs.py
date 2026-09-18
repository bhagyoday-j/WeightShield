"""
models/specs.py
===============

Single source of truth for **which models** the WeightShield dataset generator
knows about, across every architecture family:

==============  ==================================================================
category        examples
==============  ==================================================================
``cnn``         ResNet / VGG / DenseNet / MobileNet / EfficientNet / ConvNeXt / ...
``vision_transformer``  ViT, DeiT, Swin, BEiT, DINOv2
``nlp_encoder`` BERT, DistilBERT, RoBERTa, DeBERTa-v3, MPNet, ALBERT, ELECTRA
``llm``         TinyLlama, SmolLM2, Phi-2, Phi-3-mini, Gemma-2B, Qwen2.5
``audio``       Wav2Vec2, HuBERT, Whisper
``multimodal``  CLIP, SigLIP
==============  ==================================================================

Two providers are supported:

* ``torchvision`` - the ImageNet CNNs, loaded through the ``WeightsEnum`` API.
* ``huggingface`` - everything else, loaded straight from the hub
  (``huggingface_hub`` + ``safetensors``); the model class is never instantiated,
  which keeps memory usage low even for multi-billion-parameter checkpoints.

``tier`` groups the models by how expensive they are to download/analyse, which
is what ``--tier`` and ``--plan`` in ``dataset_builder.py`` operate on:

* ``core``     - the recommended 32-model set (17 CNNs incl. EfficientNet-B1
  and InceptionV3, 5 ViTs, 5 NLP encoders, 5 LLMs): 14 randomized attack rows
  per model -> 448 dataset rows (v3 preset).
* ``extended`` - the rest of the CNN zoo plus larger/more exotic transformers.

Because the core LLMs alone are ~21 GB, ``--max-size-mb`` can drop everything
above a size (``--max-size-mb 1000`` keeps the run under ~13 GB) and
``--max-elements`` caps how many weights are analysed per model.

``approx_params`` (millions) and ``approx_size_mb`` (download size) are
best-effort planning hints used by ``--plan`` and ``--max-size-mb``; the exact,
verified values are recorded per run in ``artifacts/model_provenance.csv``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

LOGGER = logging.getLogger(__name__)

#: Dataset categories (used by ``--category``).
CATEGORIES = ("cnn", "vision_transformer", "nlp_encoder", "llm", "audio", "multimodal")

#: Cost tiers (used by ``--tier``): ``core`` is the recommended set
#: (17 CNNs + 5 ViTs + 5 NLP + 5 LLMs = 32 models), ``extended`` is everything
#: else. Use ``--max-size-mb`` to drop the multi-GB checkpoints.
TIERS = ("core", "extended")

#: Supported weight providers.
PROVIDERS = ("torchvision", "huggingface")

#: Suffixes that mark a model as part of the "extended" / "heavy" tier.
PROVIDER_ALIASES = {"tv": "torchvision", "hf": "huggingface"}


@dataclass(frozen=True)
class ModelSpec:
    """One entry of the multi-family model registry.

    Attributes:
        name: Dataset friendly identifier written to ``model_name``.
        provider: ``"torchvision"`` or ``"huggingface"``.
        source_id: ``torchvision`` constructor name or Hugging Face repo id.
        family: Architecture family (``resnet``, ``vit``, ``bert``, ``llama`` ...).
        category: One of :data:`CATEGORIES`.
        tier: One of :data:`TIERS`.
        approx_params: Parameter count in millions (planning hint).
        approx_size_mb: Download size in MB (planning hint).
        final_layer: Optional explicit key override for the final-layer attack
            (only needed when the automatic discovery picks the wrong tensor).
        notes: Free-form remark (gating, unusual loading, ...).
    """

    name: str
    provider: str
    source_id: str
    family: str
    category: str
    tier: str = "extended"
    approx_params: float = 0.0
    approx_size_mb: int = 0
    final_layer: Optional[str] = None
    notes: str = ""

    @property
    def is_huggingface(self) -> bool:
        return self.provider == "huggingface"

    def as_dict(self) -> Dict[str, object]:
        return {
            "model_name": self.name,
            "provider": self.provider,
            "source_id": self.source_id,
            "family": self.family,
            "category": self.category,
            "tier": self.tier,
            "approx_params": self.approx_params,
            "approx_size_mb": self.approx_size_mb,
            "notes": self.notes,
        }


# name, provider, source_id, family, category, tier, params(M), download(MB), notes
_RAW_SPECS: List[tuple] = [
    # ------------------------------------------------------------------ CNNs --
    ("resnet18", "tv", "resnet18", "resnet", "cnn", "core", 11.7, 45, ""),
    ("resnet34", "tv", "resnet34", "resnet", "cnn", "core", 21.8, 87, ""),
    ("resnet50", "tv", "resnet50", "resnet", "cnn", "core", 25.6, 98, "DEFAULT = IMAGENET1K_V2"),
    ("resnet101", "tv", "resnet101", "resnet", "cnn", "core", 44.5, 170, ""),
    ("resnet152", "tv", "resnet152", "resnet", "cnn", "extended", 60.2, 230, ""),
    ("vgg11", "tv", "vgg11", "vgg", "cnn", "extended", 132.9, 507, ""),
    ("vgg13", "tv", "vgg13", "vgg", "cnn", "extended", 133.0, 508, ""),
    ("vgg16", "tv", "vgg16", "vgg", "cnn", "core", 138.4, 528, ""),
    ("vgg19", "tv", "vgg19", "vgg", "cnn", "core", 143.7, 548, ""),
    ("densenet121", "tv", "densenet121", "densenet", "cnn", "core", 8.0, 31, ""),
    ("densenet161", "tv", "densenet161", "densenet", "cnn", "extended", 28.7, 110, ""),
    ("densenet169", "tv", "densenet169", "densenet", "cnn", "core", 14.1, 54, ""),
    ("densenet201", "tv", "densenet201", "densenet", "cnn", "extended", 20.0, 77, ""),
    ("mobilenet_v2", "tv", "mobilenet_v2", "mobilenet", "cnn", "core", 3.5, 14, "DEFAULT = IMAGENET1K_V2"),
    ("mobilenet_v3_small", "tv", "mobilenet_v3_small", "mobilenet", "cnn", "extended", 2.5, 10, ""),
    ("mobilenet_v3_large", "tv", "mobilenet_v3_large", "mobilenet", "cnn", "core", 5.5, 21, ""),
    ("efficientnet_b0", "tv", "efficientnet_b0", "efficientnet", "cnn", "core", 5.3, 20, ""),
    ("efficientnet_b1", "tv", "efficientnet_b1", "efficientnet", "cnn", "core", 7.8, 30, "DEFAULT = IMAGENET1K_V2"),
    ("efficientnet_b2", "tv", "efficientnet_b2", "efficientnet", "cnn", "core", 9.1, 35, ""),
    ("efficientnet_b3", "tv", "efficientnet_b3", "efficientnet", "cnn", "extended", 12.2, 47, ""),
    ("efficientnet_b4", "tv", "efficientnet_b4", "efficientnet", "cnn", "extended", 19.3, 74, ""),
    ("efficientnet_v2_s", "tv", "efficientnet_v2_s", "efficientnet", "cnn", "extended", 21.5, 82, ""),
    ("efficientnet_v2_m", "tv", "efficientnet_v2_m", "efficientnet", "cnn", "extended", 54.1, 207, ""),
    ("shufflenet_v2_x0_5", "tv", "shufflenet_v2_x0_5", "shufflenet", "cnn", "extended", 1.4, 5, ""),
    ("shufflenet_v2_x1_0", "tv", "shufflenet_v2_x1_0", "shufflenet", "cnn", "core", 2.3, 9, ""),
    ("shufflenet_v2_x1_5", "tv", "shufflenet_v2_x1_5", "shufflenet", "cnn", "extended", 3.5, 13, ""),
    ("squeezenet1_0", "tv", "squeezenet1_0", "squeezenet", "cnn", "extended", 1.25, 5, ""),
    ("squeezenet1_1", "tv", "squeezenet1_1", "squeezenet", "cnn", "extended", 1.24, 5, ""),
    ("alexnet", "tv", "alexnet", "alexnet", "cnn", "extended", 61.1, 233, ""),
    ("googlenet", "tv", "googlenet", "googlenet", "cnn", "core", 13.0, 50, "auxiliary classifier included"),
    ("inception_v3", "tv", "inception_v3", "googlenet", "cnn", "core", 27.2, 104, "auxiliary classifier included"),
    ("convnext_tiny", "tv", "convnext_tiny", "convnext", "cnn", "core", 28.6, 109, ""),
    ("convnext_small", "tv", "convnext_small", "convnext", "cnn", "extended", 50.2, 192, ""),
    ("convnext_base", "tv", "convnext_base", "convnext", "cnn", "extended", 88.6, 338, ""),
    ("regnet_y_400mf", "tv", "regnet_y_400mf", "regnet", "cnn", "extended", 4.3, 17, "DEFAULT = IMAGENET1K_V2"),
    ("regnet_y_800mf", "tv", "regnet_y_800mf", "regnet", "cnn", "extended", 6.4, 25, ""),
    ("regnet_y_1_6gf", "tv", "regnet_y_1_6gf", "regnet", "cnn", "extended", 11.2, 43, ""),
    ("regnet_y_3_2gf", "tv", "regnet_y_3_2gf", "regnet", "cnn", "extended", 19.4, 74, ""),
    # -------------------------------------------------- vision transformers --
    ("vit_base", "hf", "google/vit-base-patch16-224", "vit", "vision_transformer", "core", 86.0, 330, ""),
    ("vit_large", "hf", "google/vit-large-patch16-224", "vit", "vision_transformer", "extended", 304.0, 1160, ""),
    ("deit_small", "hf", "facebook/deit-small-patch16-224", "deit", "vision_transformer", "extended", 22.0, 85, ""),
    ("deit_base", "hf", "facebook/deit-base-patch16-224", "deit", "vision_transformer", "core", 86.0, 330, ""),
    ("swin_tiny", "hf", "microsoft/swin-tiny-patch4-window7-224", "swin", "vision_transformer", "core", 28.0, 110, ""),
    ("swin_small", "hf", "microsoft/swin-small-patch4-window7-224", "swin", "vision_transformer", "extended", 50.0, 190, ""),
    ("swin_base", "hf", "microsoft/swin-base-patch4-window7-224", "swin", "vision_transformer", "extended", 88.0, 340, ""),
    ("beit_base", "hf", "microsoft/beit-base-patch16-224-pt22k-ft22k", "beit", "vision_transformer", "core", 86.0, 340, ""),
    ("dinov2_small", "hf", "facebook/dinov2-small", "dinov2", "vision_transformer", "extended", 22.0, 85, ""),
    ("dinov2_base", "hf", "facebook/dinov2-base", "dinov2", "vision_transformer", "core", 86.0, 330, ""),
    # ------------------------------------------------------------ NLP encoders --
    ("bert_base", "hf", "google-bert/bert-base-uncased", "bert", "nlp_encoder", "core", 110.0, 440, ""),
    ("bert_large", "hf", "google-bert/bert-large-uncased", "bert", "nlp_encoder", "extended", 340.0, 1340, ""),
    ("distilbert_base", "hf", "distilbert/distilbert-base-uncased", "distilbert", "nlp_encoder", "core", 66.0, 268, ""),
    ("roberta_base", "hf", "FacebookAI/roberta-base", "roberta", "nlp_encoder", "core", 125.0, 500, ""),
    ("roberta_large", "hf", "FacebookAI/roberta-large", "roberta", "nlp_encoder", "extended", 355.0, 1420, ""),
    ("albert_base", "hf", "albert/albert-base-v2", "albert", "nlp_encoder", "extended", 12.0, 47, ""),
    ("electra_small", "hf", "google/electra-small-discriminator", "electra", "nlp_encoder", "extended", 14.0, 54, ""),
    ("electra_base", "hf", "google/electra-base-discriminator", "electra", "nlp_encoder", "extended", 110.0, 440, ""),
    ("deberta_v3_base", "hf", "microsoft/deberta-v3-base", "deberta", "nlp_encoder", "core", 184.0, 740, ""),
    ("mpnet_base", "hf", "microsoft/mpnet-base", "mpnet", "nlp_encoder", "core", 110.0, 440, ""),
    # ------------------------------------------------------------------- LLMs --
    ("tinyllama_1_1b", "hf", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "llama", "llm", "core", 1100.0, 2200, "multi-GB"),
    ("smollm2_360m", "hf", "HuggingFaceTB/SmolLM2-360M", "llama", "llm", "extended", 360.0, 720, ""),
    ("phi_2", "hf", "microsoft/phi-2", "phi", "llm", "core", 2700.0, 5500, "multi-GB"),
    ("phi_3_mini", "hf", "microsoft/Phi-3-mini-4k-instruct", "phi", "llm", "core", 3800.0, 7600, "multi-GB"),
    ("gemma_2b", "hf", "google/gemma-2b", "gemma", "llm", "core", 2500.0, 5000, "gated: needs HF_TOKEN and an accepted licence"),
    ("qwen2_5_1_5b", "hf", "Qwen/Qwen2.5-1.5B", "qwen", "llm", "core", 1500.0, 3100, "multi-GB"),
    ("qwen2_5_3b", "hf", "Qwen/Qwen2.5-3B", "qwen", "llm", "extended", 3100.0, 6200, "multi-GB"),
    # ------------------------------------------------------------------ audio --
    ("wav2vec2_base", "hf", "facebook/wav2vec2-base", "wav2vec2", "audio", "extended", 95.0, 380, ""),
    ("hubert_base", "hf", "facebook/hubert-base-ls960", "hubert", "audio", "extended", 95.0, 380, ""),
    ("whisper_tiny", "hf", "openai/whisper-tiny", "whisper", "audio", "extended", 39.0, 151, ""),
    ("whisper_base", "hf", "openai/whisper-base", "whisper", "audio", "extended", 74.0, 290, ""),
    # ------------------------------------------------------------- multimodal --
    ("clip_vit_b32", "hf", "openai/clip-vit-base-patch32", "clip", "multimodal", "extended", 151.0, 600, ""),
    ("clip_vit_l14", "hf", "openai/clip-vit-large-patch14", "clip", "multimodal", "extended", 428.0, 1700, ""),
    ("siglip_base", "hf", "google/siglip-base-patch16-224", "siglip", "multimodal", "extended", 203.0, 800, ""),
]


def _build_registry() -> List[ModelSpec]:
    registry: List[ModelSpec] = []
    for row in _RAW_SPECS:
        name, provider, source_id, family, category, tier, params, size_mb, notes = row
        provider = PROVIDER_ALIASES.get(provider, provider)
        if provider not in PROVIDERS:
            raise ValueError(f"{name}: unknown provider '{provider}'")
        if category not in CATEGORIES:
            raise ValueError(f"{name}: unknown category '{category}'")
        if tier not in TIERS:
            raise ValueError(f"{name}: unknown tier '{tier}'")
        registry.append(
            ModelSpec(
                name=name,
                provider=provider,
                source_id=source_id,
                family=family,
                category=category,
                tier=tier,
                approx_params=float(params),
                approx_size_mb=int(size_mb),
                notes=notes,
            )
        )
    names = [spec.name for spec in registry]
    if len(names) != len(set(names)):
        duplicated = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"duplicated model names in the registry: {duplicated}")
    return registry


#: The full registry (72 models across 6 categories).
MODEL_ZOO: List[ModelSpec] = _build_registry()

#: name -> spec lookup.
MODEL_INDEX: Dict[str, ModelSpec] = {spec.name: spec for spec in MODEL_ZOO}

#: Tolerated spellings (``ResNet-18``, ``vgg_16``, ``qwen-2.5-1.5b`` ...).
ALIASES: Dict[str, str] = {
    "resnet_18": "resnet18",
    "resnet_34": "resnet34",
    "resnet_50": "resnet50",
    "vgg_16": "vgg16",
    "vgg_19": "vgg19",
    "densenet_121": "densenet121",
    "densenet_169": "densenet169",
    "mobilenetv2": "mobilenet_v2",
    "mobilenet_v3_small": "mobilenet_v3_small",
    "efficientnetb0": "efficientnet_b0",
    "efficientnetb1": "efficientnet_b1",
    "efficientnetb2": "efficientnet_b2",
    "efficientnet_v2s": "efficientnet_v2_s",
    "efficientnet_v2m": "efficientnet_v2_m",
    "shufflenetv2_x1_0": "shufflenet_v2_x1_0",
    "squeezenet11": "squeezenet1_1",
    "squeezenet10": "squeezenet1_0",
    "convnext": "convnext_tiny",
    "regnet": "regnet_y_400mf",
    "googlenet_aux": "googlenet",
    "vit": "vit_base",
    "vit_base_patch16_224": "vit_base",
    "deit": "deit_base",
    "swin": "swin_tiny",
    "beit": "beit_base",
    "dinov2": "dinov2_base",
    "dino_v2_base": "dinov2_base",
    "bert": "bert_base",
    "distilbert": "distilbert_base",
    "roberta": "roberta_base",
    "deberta": "deberta_v3_base",
    "mpnet": "mpnet_base",
    "tinyllama": "tinyllama_1_1b",
    "smollm2": "smollm2_360m",
    "phi2": "phi_2",
    "phi3": "phi_3_mini",
    "gemma": "gemma_2b",
    "qwen": "qwen2_5_1_5b",
    "clip": "clip_vit_b32",
    "siglip": "siglip_base",
    "wav2vec2": "wav2vec2_base",
    "hubert": "hubert_base",
    "whisper": "whisper_tiny",
}


def list_model_names() -> List[str]:
    """Names of every registered model, in registry order."""
    return [spec.name for spec in MODEL_ZOO]


def _normalise(name: str) -> str:
    """Lower-case and canonicalise a user supplied model name."""
    key = name.strip().lower().replace("-", "_").replace(" ", "").replace(".", "_")
    return ALIASES.get(key, key)


def get_spec(name: str) -> ModelSpec:
    """Look up one :class:`ModelSpec` by name.

    Raises:
        KeyError: if the name is not registered.
    """
    key = _normalise(name)
    if key not in MODEL_INDEX:
        raise KeyError(
            f"unknown model '{name}'. Known models: {', '.join(list_model_names())}"
        )
    return MODEL_INDEX[key]


def _matches(spec: ModelSpec, values: Optional[Iterable[str]], attribute: str) -> bool:
    if not values:
        return True
    wanted = {value.strip().lower() for value in values}
    if "all" in wanted:
        return True
    return str(getattr(spec, attribute)).lower() in wanted


def resolve_specs(
    names: Optional[Sequence[str]] = None,
    families: Optional[Sequence[str]] = None,
    categories: Optional[Sequence[str]] = None,
    providers: Optional[Sequence[str]] = None,
    tiers: Optional[Sequence[str]] = None,
    max_size_mb: Optional[int] = None,
    strict: bool = True,
) -> List[ModelSpec]:
    """Resolve a selection of models to :class:`ModelSpec` objects.

    Args:
        names: Explicit model names; ``None``/empty selects the whole registry
            (subject to the filters below).
        families: Keep only these architecture families (``resnet``, ``vit`` ...).
        categories: Keep only these categories (:data:`CATEGORIES`).
        providers: Keep only these providers (:data:`PROVIDERS`).
        tiers: Keep only these tiers (:data:`TIERS`).
        max_size_mb: Drop models whose estimated download exceeds this size.
        strict: Raise on an unknown model name instead of skipping it.

    Returns:
        The matching specs, in registry order, without duplicates.
    """
    if names:
        candidates: List[ModelSpec] = []
        seen = set()
        for name in names:
            try:
                spec = get_spec(name)
            except KeyError:
                if strict:
                    raise
                LOGGER.warning("skipping unknown model '%s'", name)
                continue
            if spec.name not in seen:
                seen.add(spec.name)
                candidates.append(spec)
    else:
        candidates = list(MODEL_ZOO)

    selected = [
        spec
        for spec in candidates
        if _matches(spec, families, "family")
        and _matches(spec, categories, "category")
        and _matches(spec, providers, "provider")
        and _matches(spec, tiers, "tier")
        and (max_size_mb is None or spec.approx_size_mb <= max_size_mb)
    ]
    return selected


def registry_summary(specs: Sequence[ModelSpec]) -> str:
    """One-line-per-category summary of a selection (used by ``--plan``)."""
    lines: List[str] = []
    for category in CATEGORIES:
        group = [spec for spec in specs if spec.category == category]
        if not group:
            continue
        size = sum(spec.approx_size_mb for spec in group) / 1000.0
        params = sum(spec.approx_params for spec in group) / 1000.0
        lines.append(
            f"  {category:<20}{len(group):>4} models  ~{params:>6.1f}B params  ~{size:>6.2f} GB"
        )
    total_size = sum(spec.approx_size_mb for spec in specs) / 1000.0
    total_params = sum(spec.approx_params for spec in specs) / 1000.0
    lines.append(
        f"  {'TOTAL':<20}{len(specs):>4} models  ~{total_params:>6.1f}B params  ~{total_size:>6.2f} GB"
    )
    return "\n".join(lines)
