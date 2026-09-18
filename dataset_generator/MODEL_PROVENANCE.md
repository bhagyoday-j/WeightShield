# Pretrained weight provenance

Which checkpoints the rows of `dataset.csv` were built from, in a
single place so it never has to be re-derived. Regenerated automatically by
`dataset_builder.py` on every run (`--hash-checkpoints` fills in the SHA-256 column).

Generated: 2026-09-17 07:25:14

Models: 30 (15 checkpoint files already in the local cache)

* `torchvision` rows come from `torchvision.models.get_model_weights(<architecture>).DEFAULT` (official ImageNet checkpoints, `download.pytorch.org`).
* `huggingface` rows come from the pinned hub revisions below (`huggingface_hub` + `safetensors`; the model class is never instantiated).
* Weights are always analysed as **float32**; huge checkpoints are subsampled with the
  deterministic `--max-elements` stride (recorded in the metadata file).

| model | provider | source | version | params | MB | sha256 / files |
| --- | --- | --- | --- | --- | --- | --- |
| `resnet18` | torchvision | `resnet18` | IMAGENET1K_V1 | 11,689,512 | 46.8 | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| `resnet34` | torchvision | `resnet34` | IMAGENET1K_V1 | 21,797,672 | 87.3 | `b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f` |
| `resnet50` | torchvision | `resnet50` | **IMAGENET1K_V2** | 25,557,032 | 102.5 | `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca` |
| `resnet101` | torchvision | `resnet101` | **IMAGENET1K_V2** | 44,549,160 | 178.8 | `cd907fc2a0de2292b2ba2b27d2216bc672d84632d1cf20058d01c0c03b5e020e` |
| `vgg16` | torchvision | `vgg16` | IMAGENET1K_V1 | 138,357,544 | 553.4 | `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0` |
| `vgg19` | torchvision | `vgg19` | IMAGENET1K_V1 | 143,667,240 | 574.7 | `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44` |
| `densenet121` | torchvision | `densenet121` | IMAGENET1K_V1 | 7,978,856 | 32.3 | `a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395` |
| `densenet169` | torchvision | `densenet169` | IMAGENET1K_V1 | 14,149,480 | 57.4 | `b2777c0a1f2af846bfb2cf1aa0a8985ad5fdb0baf04b1eb3671d3287558e748e` |
| `mobilenet_v2` | torchvision | `mobilenet_v2` | **IMAGENET1K_V2** | 3,504,872 | 14.3 | `7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f` |
| `mobilenet_v3_large` | torchvision | `mobilenet_v3_large` | **IMAGENET1K_V2** | 5,483,032 | 22.1 | `5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997` |
| `efficientnet_b0` | torchvision | `efficientnet_b0` | IMAGENET1K_V1 | 5,288,548 | 21.4 | `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934` |
| `efficientnet_b2` | torchvision | `efficientnet_b2` | IMAGENET1K_V1 | 9,109,994 | 36.9 | `c35c147384e385a5bab5a8eabdabbe5a3df0487ee4a554108626ae474a5bf755` |
| `shufflenet_v2_x1_0` | torchvision | `shufflenet_v2_x1_0` | IMAGENET1K_V1 | 2,278,604 | 9.2 | `5666bf0f80d1e7f8fb61f6a65742b9c27c37f3208c1f087cdcd7c1ec1aa8b848` |
| `googlenet` | torchvision | `googlenet` | IMAGENET1K_V1 | 6,624,904 | 52.1 | `1378be20a8e875cf1568b8a71654e704449655e34711a959a38b04fb34905cef` |
| `convnext_tiny` | torchvision | `convnext_tiny` | IMAGENET1K_V1 | 28,589,128 | 114.4 | `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d` |
| `vit_base` | huggingface | `google/vit-base-patch16-224` | - | - | - | - |
| `deit_base` | huggingface | `facebook/deit-base-patch16-224` | - | - | - | - |
| `swin_tiny` | huggingface | `microsoft/swin-tiny-patch4-window7-224` | - | - | - | - |
| `beit_base` | huggingface | `microsoft/beit-base-patch16-224-pt22k-ft22k` | - | - | - | - |
| `dinov2_base` | huggingface | `facebook/dinov2-base` | - | - | - | - |
| `bert_base` | huggingface | `google-bert/bert-base-uncased` | - | - | - | - |
| `distilbert_base` | huggingface | `distilbert/distilbert-base-uncased` | - | - | - | - |
| `roberta_base` | huggingface | `FacebookAI/roberta-base` | - | - | - | - |
| `deberta_v3_base` | huggingface | `microsoft/deberta-v3-base` | - | - | - | - |
| `mpnet_base` | huggingface | `microsoft/mpnet-base` | - | - | - | - |
| `tinyllama_1_1b` | huggingface | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | - | - | - | - |
| `phi_2` | huggingface | `microsoft/phi-2` | - | - | - | - |
| `phi_3_mini` | huggingface | `microsoft/Phi-3-mini-4k-instruct` | - | - | - | - |
| `gemma_2b` | huggingface | `google/gemma-2b` | - | - | - | - |
| `qwen2_5_1_5b` | huggingface | `Qwen/Qwen2.5-1.5B` | - | - | - | - |

## Notes

* `DEFAULT` resolves to the **V2** ImageNet recipe for: mobilenet_v2, mobilenet_v3_large, resnet101, resnet50.
  This is the higher-accuracy retrained checkpoint, not V1. Pin the recipe by changing
  `load_pretrained_model()` in `models/model_zoo.py` to use `weights_enum.IMAGENET1K_V1`.
* Tampered rows (`label = 1`) contain **no other pretrained weights**: they are
  in-process mutations of exactly these checkpoints, produced by `attacks/attacks.py`
  with the seeded RNG described in the README, so they are reproducible byte-for-byte.
* Checkpoints are cached (`torch.hub` for torchvision, `HF_HOME` for Hugging Face);
  re-running the generator reuses them. Exact local paths are in
  `artifacts/model_provenance.csv`.
