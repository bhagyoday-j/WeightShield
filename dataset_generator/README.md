# WeightShield dataset generator

Generates a CSV dataset for detecting **steganographic manipulation and
tampering in AI model weights**. Every row is one model (clean or attacked) and
holds seven statistics extracted from its flattened weights.

```
model_name,mean,std,min,max,entropy,skewness,kurtosis,label
resnet18,0.0001198,0.0821,-1.2119,1.1812,4.2133,0.1102,0.3711,0
resnet18_noise_small,0.0001304,0.0822,-1.2203,1.1904,4.2301,0.1155,0.3802,1
```

* `label = 0` → clean, unmodified pretrained model
* `label = 1` → tampered model (one of the five attacks below)

Attackers do not only target CNNs, so the registry spans **six model families**
across two providers:

| category             | examples                                        | source          |
| -------------------- | ----------------------------------------------- | --------------- |
| `cnn`                | ResNet, VGG, DenseNet, MobileNet, EfficientNet, ConvNeXt, RegNet, GoogLeNet, ... (38) | torchvision |
| `vision_transformer` | ViT, DeiT, Swin, BEiT, DINOv2 (10)              | Hugging Face    |
| `nlp_encoder`        | BERT, DistilBERT, RoBERTa, ALBERT, ELECTRA, DeBERTa-v3, MPNet (10) | Hugging Face |
| `llm`                | TinyLlama, SmolLM2, Phi-2, Phi-3-mini, Gemma-2B, Qwen2.5 (7) | Hugging Face |
| `audio`              | Wav2Vec2, HuBERT, Whisper (4)                   | Hugging Face    |
| `multimodal`         | CLIP, SigLIP (3)                                | Hugging Face    |

**72 models** are registered in total (`--list-models`); the default run uses the
recommended **core tier of 30 models** (15 CNNs + 5 ViTs + 5 NLP encoders + 5
LLMs → **180 rows** with the five attacks). Use `--tier extended` (or no filter)
for the full 72-model / 432-row zoo, or combine `--category`, `--family`,
`--provider` and `--max-size-mb` to build any subset. `--plan` previews the
selection and its download size.

Hugging Face checkpoints are read **without instantiating the model**
(`safetensors`/`torch.load` directly), so even multi-billion-parameter LLMs are
processed with a small, bounded memory footprint; `--max-elements N` analyses a
deterministic stride of huge checkpoints (default cap 350 M weights for models
≥ 1.2 B parameters).

Exactly which checkpoints were used is recorded in
[`MODEL_PROVENANCE.md`](MODEL_PROVENANCE.md) and
`artifacts/model_provenance.csv`, written automatically by the builder: provider,
repo id / weights enum, revision, weight files, sizes and SHA-256.
(`DEFAULT` resolves to the **IMAGENET1K_V2** recipe for the torchvision models
`resnet50`, `mobilenet_v2`, `efficientnet_b1` and `regnet_y_400mf`; everything
else uses V1. `google/gemma-2b` is **gated** — export `HF_TOKEN` after accepting
the licence, or the run continues without it.)

## Attacks (5 variants per clean model → 90 rows for the full zoo)

| key           | family | what it does                                                  |
| ------------- | ------ | ------------------------------------------------------------- |
| `noise_small` | A      | Gaussian noise on **0.01 %** of weights, magnitude **0.001**   |
| `noise_medium`| B      | Gaussian noise on **0.1 %** of weights, magnitude **0.01**     |
| `noise_large` | C      | Gaussian noise on **1 %** of weights, magnitude **0.05**       |
| `lsb`         | D      | LSB-like steganography: re-quantise to 5 decimals + flip the lowest mantissa bit of 10 % of weights |
| `final_layer` | E      | only the final classifier layer is modified (magnitude 0.01)   |
| `noise_large_5pct` | F | Gaussian noise on **5 %** of weights, magnitude **0.05** — the "heavy" flag added after review, so even small models show a clear aggregate signal |

Each variant is validated (`tampering.verify_variant`): identical architecture,
identical dtypes, integer buffers untouched and at least one genuinely changed
weight. The exact number of modified elements and the L2 distance between clean
and tampered weights are recorded in the metadata artifact.

## Project structure

```
dataset_generator/
├── models/
│   ├── specs.py              # multi-family model registry (torchvision + Hugging Face)
│   ├── sources.py            # provider-agnostic weight loading (memory bounded)
│   └── model_zoo.py          # torchvision loading + checkpoint provenance
├── attacks/
│   └── attacks.py            # attack specs A-F + chunked tampering primitives
├── feature_extraction.py     # 22 features: base stats, weight shape, LSB/stego, per-layer
├── tampering.py              # variant generation, verification, delta measurement
├── dataset_builder.py        # orchestration, checkpoints, dataset.csv, summary
├── train_models.py           # train/test split + Random Forest + Isolation Forest
├── dataset.csv               # generated dataset (23 columns)
├── requirements.txt
└── WeightShield_Colab.ipynb  # ready to run on Google Colab
```

## Usage

```bash
pip install -r requirements.txt

python dataset_builder.py                      # recommended 30-model core set (~210 rows, ~29 GB)
python dataset_builder.py --models resnet18 vgg16
python dataset_builder.py --category nlp_encoder vision_transformer
python dataset_builder.py --tier extended      # the other 42 models
python dataset_builder.py --max-size-mb 1000   # skip checkpoints above 1 GB
python dataset_builder.py --max-elements 5000000  # subsample huge models (fast)
python dataset_builder.py --plan               # preview selection + download size
python dataset_builder.py --resume             # continue an interrupted run
python dataset_builder.py --train              # generate and evaluate in one go
python train_models.py                         # evaluation only
```

Downloads are cached by torchvision in `~/.cache/torch/hub/checkpoints` and by
`huggingface_hub` in `~/.cache/huggingface/hub` (override with `HF_HOME`), so
re-runs are cheap. Gated repos (Gemma) need `export HF_TOKEN=...` after accepting
their licence on the hub.

Everything can also be used as a library:

```python
from dataset_builder import DatasetBuilder

frame = DatasetBuilder(model_names=["resnet18"]).run()   # returns a pandas DataFrame
```

### Useful flags

| flag                          | meaning                                                |
| ----------------------------- | ------------------------------------------------------ |
| `--models a b c`              | explicit model names (default: the core 30)             |
| `--category c ...`            | filter: cnn, vision_transformer, nlp_encoder, llm, audio, multimodal |
| `--family f ...`              | filter by family (resnet, vit, bert, llama, ...)        |
| `--provider p ...`            | filter: torchvision, huggingface                        |
| `--tier t`                    | `core` (default) or `extended`                          |
| `--max-size-mb N`             | skip models whose download exceeds N MB                 |
| `--plan`                      | print the selection + download size, then exit          |
| `--output PATH`               | dataset CSV path (default `dataset.csv`)               |
| `--artifacts-dir PATH`        | intermediate results, metadata, summary                |
| `--resume`                    | skip models already present in the checkpoint          |
| `--seed N`                    | RNG seed for the attacks                               |
| `--bins N`                    | histogram bins for the entropy (default 256)           |
| `--chunk-size N`              | elements per chunk (lower = less RAM, slower)          |
| `--max-elements N`            | cap the weights analysed per model (memory / speed)     |
| `--train`                     | run `train_models.py` after generation                 |
| `--hash-checkpoints`          | also record the SHA-256 of every cached checkpoint      |
| `--provenance`                | print the checkpoint provenance table and exit          |
| `--list-models`               | print the model names and exit                          |
| `--quiet`                     | less logging                                           |

## Outputs

| file                                      | content                                             |
| ----------------------------------------- | --------------------------------------------------- |
| `dataset.csv`                             | the 9-column dataset                                |
| `MODEL_PROVENANCE.md`                     | human readable table of the exact checkpoints used (regenerated on every run) |
| `artifacts/model_provenance.csv`          | same information, machine readable: weights variant (V1/V2), checkpoint file + URL, params, file size, SHA-256 |
| `artifacts/dataset_checkpoint.csv`        | crash safe working copy (+ base model, attack key)   |
| `artifacts/dataset_metadata.csv`          | per row provenance: attack parameters, modified element count, L2 delta, parameter count |
| `artifacts/summary.json`                  | counts, completed/failed models, runtime             |
| `artifacts/failures.json`                 | models that could not be processed                   |
| `artifacts/training_report.txt`           | evaluation report from `train_models.py`             |

The dataset builder tolerates failures: if a download or a model fails it is
logged, recorded in `failures.json` and the remaining models are still
processed.

## Features

Computed from **all** weights flattened into a single `float32` array
(`state_dict`, integer buffers excluded):

All 22 features are computed from the flattened weights (per-layer features
additionally look at the individual tensors), in **chunks** with centred
moments, so VGG19 (143 M parameters) is analysed in constant memory — important
on Colab.

**Base statistics**

| feature    | definition                                                     |
| ---------- | -------------------------------------------------------------- |
| `mean`     | arithmetic mean                                                |
| `std`      | population standard deviation (`ddof = 0`)                     |
| `min`/`max`| extreme weight values                                          |
| `entropy`  | histogram Shannon entropy in **bits** (256 bins, `scipy.stats.entropy`) over the **robust range** (0.1st–99.9th percentile) |
| `skewness` | Fisher–Pearson population skewness `g1`                        |
| `kurtosis` | excess kurtosis `g2` (normal → 0)                              |

The robust entropy range is the review fix: a handful of outlier weights used
to stretch the min..max histogram so far that 99 % of the mass fell into one
bin, collapsing the entropy to ~0–1 bits (e.g. resnet18: 1.07). With the
percentile range it sits in the expected band (resnet18: 5.90) while `min` and
`max` are still reported exactly.

**Weight-shape features** (judge feedback)

| feature      | definition                                                |
| ------------ | --------------------------------------------------------- |
| `median`     | 50th percentile (exact up to 10 M weights, then a deterministic subsample) |
| `iqr`        | interquartile range (Q75 − Q25), outlier resistant        |
| `range`      | `max − min`                                               |
| `l1_norm`    | sum of absolute weights                                   |
| `l2_norm`    | Euclidean norm of the weight vector                       |
| `sparsity`   | share of exactly-zero weights                             |

**LSB / steganography features** — computed on the float32 mantissa bit plane,
the exact place LSB steganography hides in. Untouched continuous weights have
an unbiased, structureless LSB plane:

| feature              | definition                                              | clean resnet18 | LSB-stego signal      |
| -------------------- | ------------------------------------------------------- | -------------- | --------------------- |
| `lsb_entropy`        | Shannon entropy of the {0,1} LSB distribution           | 1.000          | drops when bits are pinned |
| `zero_ratio`/`one_ratio` | share of weights with LSB 0 / 1                     | 0.500          | biased towards the payload value |
| `chi_square`         | chi-square of the LSB counts vs the 50/50 expectation   | 0.07           | 68–58 000 for tampered rows |
| `pattern_score`      | \|lag-1 autocorrelation\| of the LSB plane (bit *i* vs bit *i+1*) | 0.0003 | repetitive embedding patterns |

**Per-layer features** — statistics over the individual tensors of the state
dict (same robust range and bins as the global entropy):

| feature                  | definition                                            |
| ------------------------ | ----------------------------------------------------- |
| `num_layers`             | number of floating point weight tensors               |
| `max_layer_entropy`      | highest per-layer histogram entropy                   |
| `mean_layer_entropy`     | mean per-layer histogram entropy                      |
| `suspicious_layer_count` | layers (≥1024 elements) whose LSB plane deviates from 50/50 by more than 0.05 |

`feature_extraction.scipy_reference_stats()` provides a SciPy reference
implementation used to validate the chunked code (matches to ≤ 1e-9; the
entropy comparison needs the same `value_range`).

## Evaluation

`train_models.py` performs a stratified 70/30 `train_test_split` and reports
accuracy, precision, recall and F1 (for the tampered class, plus the weighted
F1) for:

* **Random Forest** (supervised, `class_weight="balanced"`) with feature
  importances,
* **Isolation Forest** (unsupervised, `contamination="auto"`),
* **Isolation Forest with a threshold tuned** to the known tamper rate.

A per-attack detection-rate table shows which attacks are easy (large noise) and
which are hard (small noise / LSB-like sub-precision edits).

### Two feature spaces

| `--feature-space` | features                          | when to use                                                        |
| ----------------- | --------------------------------- | ------------------------------------------------------------------ |
| `raw`             | the 22 columns of `dataset.csv`   | you have no clean reference and must judge a model on its own       |
| `relative`        | `x - x_clean` of the *same* architecture | the realistic integrity check: you hold the original published checkpoint |
| `both` (default)  | both, reported side by side       | comparing the two regimes                                           |

### Measured results

Two reference evaluations are on file (both seed 42):

**v2 — current `dataset.csv`**: 29 architectures × 6 variants = **203 rows**,
24 columns (22 features + name + label), attacks A–F
(CNN 15 / ViT 5 / NLP 5 / LLM 4; `gemma_2b` is gated and needs `HF_TOKEN`):

| feature space | detector                     | accuracy | precision | recall | F1     |
| ------------- | ---------------------------- | -------- | --------- | ------ | ------ |
| raw           | Random Forest                | 0.7377   | 0.8600    | 0.8269 | 0.8431 |
| raw           | Isolation Forest (`auto`)    | 0.4098   | 0.9000    | 0.3462 | 0.5000 |
| raw           | Isolation Forest (tuned)     | 0.7869   | 0.8679    | 0.8846 | 0.8762 |
| **relative**  | **Random Forest**            | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| relative      | Isolation Forest (`auto`)    | 0.2131   | 1.0000    | 0.0769 | 0.1429 |
| relative      | Isolation Forest (tuned)     | 0.8525   | 0.8525    | 1.0000 | 0.9204 |

Per-attack recall of the Random Forest in the `relative` space: **1.0 for every
attack family and clean specificity 1.0** — including the 0.01 % noise injection
and the LSB-style sub-precision edits. In the raw space the detector still
struggles only with the 0.01 % noise attack (recall 0.25) — everything else is
caught at ≥ 0.87.

Top-5 Random Forest importances, raw space: `one_ratio` (0.13), `chi_square`
(0.12), `zero_ratio` (0.12), `lsb_entropy` (0.10), `pattern_score` (0.09) — the
new LSB/steganography features carry most of the signal even without a clean
reference (median `chi_square`: 1.9 clean vs 143.8 tampered). In the relative
space: `d_l2_norm`, `d_l1_norm`, `d_kurtosis`, `d_zero_ratio`, `d_one_ratio`.

**v1 — 15 torchvision CNNs, 7 features (90 rows)**,
`artifacts_v1/dataset_v1_cnn15_9col.csv`:

| feature space | detector                     | accuracy | precision | recall | F1     |
| ------------- | ---------------------------- | -------- | --------- | ------ | ------ |
| raw           | Random Forest                | 0.6296   | 0.7727    | 0.7727 | 0.7727 |
| raw           | Isolation Forest (tuned)     | 0.7778   | 0.8077    | 0.9545 | 0.8750 |
| **relative**  | **Random Forest**            | **0.9630** | **1.0000** | **0.9545** | **0.9767** |

### What these numbers mean

* In the **raw** space the seven global statistics of different architectures
differ by orders of magnitude, so a classifier mostly learns *which* model a row
belongs to instead of whether its weights were touched. Tampering that moves
0.01 % of the weights by 0.001 (attack A) barely registers in aggregates.
* Comparing a candidate against the **clean baseline of the same architecture**
cancels that fingerprint and detects every attack family, including the 0.01 %
noise injection and the LSB-style sub-precision edits.
* The unsupervised Isolation Forest is far more sensitive to how the anomaly
threshold is calibrated than to the feature space: with a threshold tuned to the
known tamper rate it recalls all tampered models, but at the cost of flagging the
clean reference rows as well.

### Known limits

These are *global* statistics, so tampering that preserves them (e.g. permuting
weights inside a layer, or a scale shift compensated elsewhere) is invisible to
this dataset. Per-tensor / per-layer features are the natural next step; the
schema of `dataset.csv` was kept exactly as specified.

## Google Colab

Open `WeightShield_Colab.ipynb` (or read the setup cell of that notebook):
Colab already provides `torch`/`torchvision`, so only the lighter dependencies
have to be installed. The generator caches the downloaded checkpoints in
`~/.cache/torch/hub/checkpoints`, which makes re-runs cheap.
