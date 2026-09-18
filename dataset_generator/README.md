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
LLMs → **1 + 13 randomized attack variants per model = 420 rows**, see the
attack plan below). Use `--tier extended` (or no filter) for the full
72-model / 1,008-row zoo, or combine `--category`, `--family`, `--provider`
and `--max-size-mb` to build any subset. `--plan` previews the selection, its
download size and the resulting row count.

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

## Attacks

### v3 preset (default): randomized attack variants — 13 rows per clean model

Since the v3 preset the builder generates **randomized** variants: every attack
slot draws fresh parameters, so the dataset carries no fixed
"attack name → parameters" mapping a classifier could key on (attack-leakage
prevention — the sampled values are recorded per row in
`artifacts/dataset_metadata.csv` for auditability, the dataset itself only
stores the family name):

| family         | count per model | randomized parameters                                                    |
| -------------- | --------------- | ------------------------------------------------------------------------ |
| `noise`        | 3               | fraction **0.05–5 %** of weights, sigma **0.0005–0.1**, 20 % restricted to a random layer subset |
| `lsb`          | 2               | fraction **0.05–5 %** of weights, re-quantisation to 2–6 decimals, mantissa bit 0–2 |
| `quantize`     | 2               | decimal precision **2/3/4/5/6**, 30 % restricted to a random layer subset |
| `final_layer`  | 2               | fraction **1–20 %** of the classifier weights, sigma **0.0005–0.1**       |
| `random_layer` | 2               | **1–8 random layers** (≥ 1024 elements, classifier excluded), noise on 5–40 % of them |
| `mixed`        | 2               | **noise + LSB + quantization** combined, each step freshly randomized     |

Together with the 1 clean row that is **14 rows per model**: 30 core models →
420 rows, the full 72-model zoo → 1,008 rows. The plan is configurable
(`--variants noise=3 lsb=2 quantize=2 final_layer=2 random_layer=2 mixed=2` is
the default) and reproducible (per-model parameter streams seeded from
`<seed>:<model_name>`).

### legacy preset: fixed attacks A–H (`--preset legacy`)

| key           | family | what it does                                                  |
| ------------- | ------ | ------------------------------------------------------------- |
| `noise_small` | A      | Gaussian noise on **0.01 %** of weights, magnitude **0.001**   |
| `noise_medium`| B      | Gaussian noise on **0.1 %** of weights, magnitude **0.01**     |
| `noise_large` | C      | Gaussian noise on **1 %** of weights, magnitude **0.05**       |
| `lsb`         | D      | LSB-like steganography: re-quantise to 5 decimals + flip the lowest mantissa bit of 10 % of weights |
| `final_layer` | E      | only the final classifier layer is modified (magnitude 0.01)   |
| `noise_large_5pct` | F | Gaussian noise on **5 %** of weights, magnitude **0.05** — the "heavy" flag added after review, so even small models show a clear aggregate signal |
| `quantize_3dp`| G      | **decimal re-quantisation**: every weight rounded to **3 decimal places** — a repository published at coarse precision; the distribution barely moves but the decimal-precision features collapse |
| `quantize_6dp`| H      | **low-precision re-write**: every weight rounded to **6 decimal places** — accurate enough to look harmless, strong enough to carry a payload in the destroyed digits |

Attacks G and H exist because the review flagged that most weight-level
steganography tools manipulate *least significant digits* rather than the weight
distribution; they are what the quantization feature group below is built to
catch. Every variant (v3 *and* legacy) is validated (`tampering.verify_variant`):
identical architecture, identical dtypes, integer buffers untouched and at
least one genuinely changed weight; modified element counts and the L2 distance
to the clean weights are recorded in the metadata artifact.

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
│   └── attacks.py            # attack specs A-H + chunked tampering primitives
├── feature_extraction.py     # 27 features: base stats, weight shape, LSB/stego,
│                             #   quantization/decimal precision, per-layer
├── tampering.py              # variant generation, verification, delta measurement
├── dataset_builder.py        # orchestration, checkpoints, dataset.csv, summary
├── train.py                  # RF + XGBoost + Isolation Forest, ROC-AUC, plots,
│                             #   feature_importance.csv (grouped, leakage-safe split)
├── train_models.py           # previous evaluator (raw/relative feature spaces)
├── dataset.csv               # generated dataset (29 columns)
├── dataset_summary.json      # total/clean/tampered samples, model count, attack distribution
├── requirements.txt
└── WeightShield_Colab.ipynb  # ready to run on Google Colab
```

## Usage

```bash
pip install -r requirements.txt

python dataset_builder.py                      # recommended 30-model core set (420 rows, ~33 GB)
python dataset_builder.py --models resnet18 vgg16
python dataset_builder.py --category nlp_encoder vision_transformer
python dataset_builder.py --tier extended      # the other 42 models
python dataset_builder.py --max-size-mb 1000   # skip checkpoints above 1 GB
python dataset_builder.py --max-elements 5000000  # subsample huge models (fast)
python dataset_builder.py --variants noise=3 lsb=2 quantize=2 final_layer=2 random_layer=2 mixed=2
python dataset_builder.py --preset legacy      # fixed attacks A-H instead of the randomized v3 plan
python dataset_builder.py --plan               # preview selection + download size + row count
python dataset_builder.py --resume             # continue an interrupted run
python dataset_builder.py --train              # generate and evaluate in one go
python train.py                                # RF + XGBoost + Isolation Forest, ROC-AUC, plots
python train.py --model rf iso --split row     # subset of detectors, naive row split
python train_best_model.py                     # model search + export to backend/model/*.pkl
python train_models.py                         # previous evaluation (raw/relative spaces)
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
| `--preset p`                  | `v3` = randomized attack variants (default) or `legacy` = fixed attacks A-H |
| `--variants f=n ...`          | v3: variants per attack family (default: noise=3 lsb=2 quantize=2 final_layer=2 random_layer=2 mixed=2) |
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
| `dataset.csv`                             | the dataset: `model_name` + 27 features + `label`    |
| `dataset_summary.json`                    | compact run summary next to the dataset: `total_samples`, `clean_samples`, `tampered_samples`, `model_count`, `attack_distribution` |
| `MODEL_PROVENANCE.md`                     | human readable table of the exact checkpoints used (regenerated on every run) |
| `artifacts/model_provenance.csv`          | same information, machine readable: weights variant (V1/V2), checkpoint file + URL, params, file size, SHA-256 |
| `artifacts/dataset_checkpoint.csv`        | crash safe working copy (+ base model, attack key)   |
| `artifacts/dataset_metadata.csv`          | per row provenance: attack parameters (incl. the **sampled** randomized parameters), modified element count, L2 delta, parameter count |
| `artifacts/precision_histograms.csv`      | the **full** decimal-place histogram of every row (`places_0` … `places_12`, `places_13plus`) — the queryable form behind the scalar `precision_histogram` column |
| `artifacts/summary.json`                  | counts, completed/failed models, runtime             |
| `artifacts/failures.json`                 | models that could not be processed                   |
| `artifacts/training_report.txt`           | evaluation report from `train.py`                    |
| `artifacts/confusion_matrix.png`          | confusion matrix of the best supervised detector     |
| `artifacts/feature_importance.png`        | ranked feature importances (plot)                    |
| `artifacts/feature_importance.csv`        | importances of every supervised model (CSV export)   |
| `artifacts/metrics.json`                  | all detector metrics incl. ROC-AUC, machine readable |

The dataset builder tolerates failures: if a download or a model fails it is
logged, recorded in `failures.json` and the remaining models are still
processed.

## Features

Computed from **all** weights flattened into a single `float32` array
(`state_dict`, integer buffers excluded):

All 27 features are computed from the flattened weights (per-layer features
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

**Quantization / decimal-precision features** — the review asked for these
because many steganography methods manipulate *least significant digits* rather
than the weight distribution. They are computed on a deterministic subsample of
at most 1 M weights (exact zeros excluded, `sparsity` covers them):

| feature                     | definition                                             | clean             | 3-decimal re-quantisation |
| --------------------------- | ------------------------------------------------------ | ----------------- | ------------------------- |
| `unique_values_ratio`       | distinct values ÷ sampled weights                      | ~0.994 (all distinct) | **0.001** (coarse grid collapses them) |
| `min_decimal_places_median` | median smallest `p` with `float32(round(w, p)) == w`   | 9 (needs many digits) | **3** |
| `precision_low_ratio`       | share of weights on a coarse grid (`p <= 6`)           | 0.0032            | **1.0000** |
| `precision_histogram`       | Shannon entropy (bits) of the `p` histogram (`0..12`, `13+`) | 1.567       | 0.451 |
| `decimal_pattern_score`     | base-10 digital-signature test on the 6th significant digit (chi-square ÷ n; ~1e-5 when unbiased) | 1.5e-05 | **9.0** |

`decimal_pattern_score` is the digit-level counterpart of the LSB `chi_square`:
zero-pinned trailing digits (quantisation) or a payload written into the last
significant digit both blow it up by ~6 orders of magnitude.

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

### `train.py` (default)

Trains three detectors on the 27 features and reports accuracy, precision,
recall, F1 (tampered class) and **ROC-AUC** plus the confusion matrix for:

* **Random Forest** (supervised, `class_weight="balanced"`),
* **XGBoost** (supervised gradient boosting; skipped gracefully when the
  optional package is not installed),
* **Isolation Forest** (unsupervised anomaly detector, labels never used to fit).

The default split is **grouped by base model** (`GroupShuffleSplit`): entire
architectures are held out, so the score measures generalization to unseen
models instead of memorizing per-architecture fingerprints (use `--split row`
for the naive comparison split). All feature importances are ranked, plotted
and exported:

```
artifacts/training_report.txt     human readable evaluation report
artifacts/confusion_matrix.png    best supervised detector
artifacts/feature_importance.png  ranked importances (plot)
artifacts/feature_importance.csv  importances of every supervised model
artifacts/metrics.json            all metrics incl. ROC-AUC (machine readable)
```

### `train_best_model.py` (production export)

Searches Random Forest / Extra Trees / Histogram GB (± XGBoost) in two feature
transforms (`raw`, `signed_log`) with **5-fold StratifiedGroupKFold** (grouped
by base model, threshold tuned per fold on macro-F1), picks the winner by
out-of-fold ROC-AUC, refits it on all data and exports it:

```
backend/model/weightshield_detector.pkl   joblib bundle: model + transform + threshold + features
backend/model/model_metadata.json         algorithm, CV metrics, usage
backend/model/predict.py                  loader: predict_features / predict_state_dict / predict_file
```

The exported detector scores a *single* checkpoint's 27 statistics (no clean
reference required). Current reference numbers on the legacy dataset:
**ROC-AUC 0.906** on unseen architectures, tampered recall 1.0 (clean
specificity 0.18 at the macro-F1 threshold - raw-space noise attacks remain
hard; use the relative space when a clean reference is available).

### `train_models.py` (legacy)

The previous evaluator remains available: stratified 70/30 split and
accuracy/precision/recall/F1 for the Random Forest and Isolation Forest in two
feature spaces (see below).

* **Random Forest** (supervised, `class_weight="balanced"`) with feature
  importances,
* **Isolation Forest** (unsupervised, `contamination="auto"`),
* **Isolation Forest with a threshold tuned** to the known tamper rate.

A per-attack detection-rate table shows which attacks are easy (large noise) and
which are hard (small noise / LSB-like sub-precision edits).

### Two feature spaces (train_models.py)

| `--feature-space` | features                          | when to use                                                        |
| ----------------- | --------------------------------- | ------------------------------------------------------------------ |
| `raw`             | the 27 columns of `dataset.csv`   | you have no clean reference and must judge a model on its own       |
| `relative`        | `x - x_clean` of the *same* architecture | the realistic integrity check: you hold the original published checkpoint |
| `both` (default)  | both, reported side by side       | comparing the two regimes                                           |

### Measured results

Two reference evaluations are on file (both seed 42):

**v2 — legacy `dataset.csv` (fixed attacks A–H)**: 29 architectures × 6 variants = **203 rows**,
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

*(The v2 numbers below were measured before the randomized v3 attack plan; they
remain a valid reference for the legacy preset and the raw/relative feature-space
comparison. Regenerate the dataset with `python dataset_builder.py --train` and
`train.py` for current numbers.)*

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

* Tampering that preserves *every* statistic (e.g. permuting weights inside a
  layer, or a scale shift compensated elsewhere) is still invisible to a purely
  statistical detector — per-tensor / per-layer features are the natural next
  step.
* Decimal-precision features only see the digits a checkpoint can express: the
  `quantize_*` attacks below reproduce exactly the *float32 nearest* to a coarse
  decimal grid (`float32(round(w, p)) == w`), which is how a re-written
  checkpoint actually behaves. Payloads carried in digits that float32 cannot
  represent are out of scope for any file-level scan.

## Google Colab

Open `WeightShield_Colab.ipynb` (or read the setup cell of that notebook):
Colab already provides `torch`/`torchvision`, so only the lighter dependencies
have to be installed. The generator caches the downloaded checkpoints in
`~/.cache/torch/hub/checkpoints`, which makes re-runs cheap.
