# WeightShield - Final Evaluation Report

_Generated 2026-09-18 10:35:36 by `evaluate_models.py`_

## 1. Dataset Summary

- **Rows:** 243 (one row = one checkpoint variant)
- **Features:** 27 statistical weight features
- **Architecture families (groups):** 27
- **Data quality:** 0 duplicate rows, 0 missing values, 0 infinite values

## 2. Class Distribution

| Class | Count | Share |
|---|---|---|
| Clean (label 0) | 27 | 11.11 % |
| Suspicious (label 1) | 216 | 88.89 % |
| **Total** | **243** | **100 %** |

Imbalance ratio 1 : 8.0 - handled with `class_weight='balanced'` (and `scale_pos_weight` for XGBoost / `class_weight` for LightGBM).

## 3. Split Strategy Comparison

A random row split leaks the architecture fingerprint of every model family into the training set. The architecture-aware `GroupShuffleSplit` (grouped by `base_model`) holds out entire architectures, which is the honest production scenario: **the scanner meets checkpoint families it has never seen**.

| Split | Accuracy | Precision | Recall | F1 | ROC-AUC | Test architectures |
|---|---|---|---|---|---|---|
| random_split | 0.7671 | 0.8871 | 0.8462 | 0.8661 | 0.7587 | 24 |
| architecture_aware_split | 0.8395 | 0.9403 | 0.8750 | 0.9065 | 0.8526 | 9 |

On this seed the grouped split even scores **12.4 % ROC-AUC higher** than the random split - with only ~8 held-out architectures the per-split variance is large, and a random split that leaks fingerprints is not guaranteed to score higher. The grouped split remains the honest estimator because its errors are architecture-level, which is why all subsequent numbers use it.

## 4. Model Comparison (architecture-aware hold-out)

| Rank | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Specificity | Balanced Acc. |
|---|---|---|---|---|---|---|---|---|
| 1 | random_forest | 0.8395 | 0.9403 | 0.8750 | 0.9065 | 0.8526 | 0.5556 | **0.7153** |
| 2 | xgboost | 0.8765 | 0.9189 | 0.9444 | 0.9315 | 0.8264 | 0.3333 | **0.6389** |
| 3 | lightgbm | 0.8025 | 0.9000 | 0.8750 | 0.8873 | 0.8002 | 0.2222 | **0.5486** |
| 4 | isolation_forest | 0.8642 | 0.8961 | 0.9583 | 0.9262 | 0.5980 | 0.1111 | **0.5347** |
| 5 | extra_trees | 0.8889 | 0.8889 | 1.0000 | 0.9412 | 0.8603 | 0.0000 | **0.5000** |

The unsupervised **Isolation Forest** (trained without labels) is included as a reference point only: it approximates the zero-labelling scenario.

**Best model: `random_forest`** (highest balanced accuracy; ROC-AUC 0.8526).

## 5. Threshold Search (0.05 - 0.95)

Searched on the best model's out-of-fold scores (GroupKFold over architecture families):

- **Maximize balanced accuracy:** threshold **0.77** (balanced accuracy 0.8287, macro-F1 0.6688)
- **Maximize macro F1:** threshold **0.47** (macro-F1 0.7338, balanced accuracy 0.7569)
**Recommended production threshold: 0.77** (balanced accuracy objective).

## 6. Feature Importance (top 10)

| Rank | Feature | Importance |
|---|---|---|
| 1 | `zero_ratio` | 0.1061 |
| 2 | `chi_square` | 0.1060 |
| 3 | `one_ratio` | 0.1057 |
| 4 | `lsb_entropy` | 0.0835 |
| 5 | `precision_low_ratio` | 0.0744 |
| 6 | `precision_histogram` | 0.0687 |
| 7 | `pattern_score` | 0.0673 |
| 8 | `decimal_pattern_score` | 0.0647 |
| 9 | `unique_values_ratio` | 0.0421 |
| 10 | `entropy` | 0.0365 |

The steganography-oriented features (LSB bit plane, decimal precision, per-layer entropy) dominate - exactly the signals that distinguish *tampered* weights from architecture-level statistical noise.

## 7. Key Metrics of the Best Model

- **ROC-AUC:** 0.8526
- **Precision:** 0.9403
- **Recall (suspicious detection rate):** 0.8750
- **Specificity (clean pass rate):** 0.5556
- **F1:** 0.9065
- **Balanced accuracy:** 0.7153
- **Decision threshold:** 0.77

## 8. Limitations

- The dataset contains 27 architecture families from two providers (torchvision / Hugging Face); architectures outside these families may behave differently.
- Tampered variants are synthetically generated (noise, LSB embedding, quantization, layer edits) - real-world attacks may leave subtler or different statistical footprints.
- The grouped hold-out keeps ~7-8 architectures for testing; metric confidence intervals at this test size are wide (a single architecture can swing the score).
- Clean rows (27) are the minority class; specificity estimates rest on few examples.
- The detector is fitted on raw 27-feature vectors without a clean reference baseline, so architecture-level statistics partially overlap with tamper signatures.

## 9. Future Improvements

- Add genuinely held-out *unseen* architectures (rebuild the dataset with new model families) to confirm out-of-distribution generalization.
- Calibrate probabilities (isotonic regression) so the risk score is a calibrated probability.
- Add adversarial attack families (partial LSB embedding of single layers, mixed precision re-quantisation, payload compression) to harden the detector.
- Port the risk engine thresholds to a per-architecture reference baseline once clean reference checkpoints can be shipped with the scanner.
- Track drift: monitor the feature distribution of scanned models in production and re-train when it drifts away from the training distribution.

---

*Report artifacts: `split_comparison.csv`, `model_comparison.csv/png`, `threshold_search.csv`, `threshold_curve.png`, `best_threshold.json`, `feature_importance.csv/png`, `shap_summary.png`, `sample_explanations.json`, `oof_predictions.csv`, `dataset_report.json`.*
