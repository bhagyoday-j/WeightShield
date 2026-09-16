# Pretrained weight provenance

Which checkpoints the rows of `dataset.csv` were built from, in a
single place so it never has to be re-derived. Regenerated automatically by
`dataset_builder.py` on every run (`--hash-checkpoints` fills in the SHA-256 column).

Generated: 2026-09-16 21:36:03

Models: 30 (29 checkpoint files already in the local cache)

* `torchvision` rows come from `torchvision.models.get_model_weights(<architecture>).DEFAULT` (official ImageNet checkpoints, `download.pytorch.org`).
* `huggingface` rows come from the pinned hub revisions below (`huggingface_hub` + `safetensors`; the model class is never instantiated).
* Weights are always analysed as **float32**; huge checkpoints are subsampled with the
  deterministic `--max-elements` stride (recorded in the metadata file).

| model | provider | source | version | params | MB | sha256 / files |
| --- | --- | --- | --- | --- | --- | --- |
| `resnet18` | torchvision | `resnet18` | IMAGENET1K_V1 | 11,689,512 | 46.8 | resnet18-f37072fd.pth (46.8 MB) |
| `resnet34` | torchvision | `resnet34` | IMAGENET1K_V1 | 21,797,672 | 87.3 | resnet34-b627a593.pth (87.3 MB) |
| `resnet50` | torchvision | `resnet50` | **IMAGENET1K_V2** | 25,557,032 | 102.5 | resnet50-11ad3fa6.pth (102.5 MB) |
| `resnet101` | torchvision | `resnet101` | **IMAGENET1K_V2** | 44,549,160 | 178.8 | resnet101-cd907fc2.pth (178.8 MB) |
| `vgg16` | torchvision | `vgg16` | IMAGENET1K_V1 | 138,357,544 | 553.4 | vgg16-397923af.pth (553.4 MB) |
| `vgg19` | torchvision | `vgg19` | IMAGENET1K_V1 | 143,667,240 | 574.7 | vgg19-dcbb9e9d.pth (574.7 MB) |
| `densenet121` | torchvision | `densenet121` | IMAGENET1K_V1 | 7,978,856 | 32.3 | densenet121-a639ec97.pth (32.3 MB) |
| `densenet169` | torchvision | `densenet169` | IMAGENET1K_V1 | 14,149,480 | 57.4 | densenet169-b2777c0a.pth (57.4 MB) |
| `mobilenet_v2` | torchvision | `mobilenet_v2` | **IMAGENET1K_V2** | 3,504,872 | 14.3 | mobilenet_v2-7ebf99e0.pth (14.3 MB) |
| `mobilenet_v3_large` | torchvision | `mobilenet_v3_large` | **IMAGENET1K_V2** | 5,483,032 | 22.1 | mobilenet_v3_large-5c1a4163.pth (22.1 MB) |
| `efficientnet_b0` | torchvision | `efficientnet_b0` | IMAGENET1K_V1 | 5,288,548 | 21.4 | efficientnet_b0_rwightman-7f5810bc.pth (21.4 MB) |
| `efficientnet_b2` | torchvision | `efficientnet_b2` | IMAGENET1K_V1 | 9,109,994 | 36.9 | efficientnet_b2_rwightman-c35c1473.pth (36.9 MB) |
| `shufflenet_v2_x1_0` | torchvision | `shufflenet_v2_x1_0` | IMAGENET1K_V1 | 2,278,604 | 9.2 | shufflenetv2_x1-5666bf0f80.pth (9.2 MB) |
| `googlenet` | torchvision | `googlenet` | IMAGENET1K_V1 | 6,624,904 | 52.1 | googlenet-1378be20.pth (52.1 MB) |
| `convnext_tiny` | torchvision | `convnext_tiny` | IMAGENET1K_V1 | 28,589,128 | 114.4 | convnext_tiny-983f1562.pth (114.4 MB) |
| `vit_base` | huggingface | `google/vit-base-patch16-224` | 3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3 | 86,567,656 | 346.3 | model.safetensors (346.3 MB) |
| `deit_base` | huggingface | `facebook/deit-base-patch16-224` | fb2c78a54a5637dec350432794f7b93e31f910c9 | 86,567,656 | 346.4 | pytorch_model.bin (346.4 MB) |
| `swin_tiny` | huggingface | `microsoft/swin-tiny-patch4-window7-224` | d00d478bfaf1f417d34a1186673ad4b4be264c51 | 28,317,166 | 113.4 | model.safetensors (113.4 MB) |
| `beit_base` | huggingface | `microsoft/beit-base-patch16-224-pt22k-ft22k` | 9da301148150e37e533abef672062fa49f6bda4f | 103,023,421 | 414.0 | pytorch_model.bin (414.0 MB) |
| `dinov2_base` | huggingface | `facebook/dinov2-base` | f9e44c814b77203eaa57a6bdbbd535f21ede1415 | 86,580,480 | 346.3 | model.safetensors (346.3 MB) |
| `bert_base` | huggingface | `google-bert/bert-base-uncased` | 86b5e0934494bd15c9632b12f734a8a67f723594 | 110,106,428 | 440.4 | model.safetensors (440.4 MB) |
| `distilbert_base` | huggingface | `distilbert/distilbert-base-uncased` | 12040accade4e8a0f71eabdb258fecc2e7e948be | 66,985,530 | 268.0 | model.safetensors (268.0 MB) |
| `roberta_base` | huggingface | `FacebookAI/roberta-base` | e2da8e2f811d1448a5b465c236feacd80ffbac7b | 124,697,947 | 498.8 | model.safetensors (498.8 MB) |
| `deberta_v3_base` | huggingface | `microsoft/deberta-v3-base` | 8ccc9b6f36199bec6961081d44eb72fb3f7353f3 | 185,537,893 | 371.1 | pytorch_model.bin (371.1 MB) |
| `mpnet_base` | huggingface | `microsoft/mpnet-base` | 6996ce1e91bd2a9c7d7f61daec37463394f73f09 | 132,993,790 | 532.0 | model.safetensors (532.0 MB) |
| `tinyllama_1_1b` | huggingface | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | fe8a4ea1ffedaf415f4da2f062534de366a451e6 | 1,100,048,384 | 2200.1 | model.safetensors (2200.1 MB) |
| `phi_2` | huggingface | `microsoft/phi-2` | 810d367871c1d460086d9f82db8696f2e0a0fcd0 | 2,779,683,840 | 5559.4 | model-00002-of-00002.safetensors (563.8 MB); model-00001-of-00002.safetensors (4995.6 MB) |
| `phi_3_mini` | huggingface | `microsoft/Phi-3-mini-4k-instruct` | f39ac1d28e925b323eae81227eaba4464caced4e | 3,821,079,552 | 7642.2 | model-00002-of-00002.safetensors (2669.7 MB); model-00001-of-00002.safetensors (4972.5 MB) |
| `gemma_2b` | huggingface | `google/gemma-2b` | - | - | - | - |
| `qwen2_5_1_5b` | huggingface | `Qwen/Qwen2.5-1.5B` | 8faed761d45a263340a0528343f099c05c9a4323 | 1,543,714,304 | 3087.5 | model.safetensors (3087.5 MB) |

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
