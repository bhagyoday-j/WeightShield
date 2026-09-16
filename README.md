# WeightShield
Detect malware hidden in AI model weights

`dataset_generator/` builds the detection dataset: statistical features of
pretrained models (clean) plus five tampering variants each (noise injection,
LSB-style sub-precision edits, final-layer tampering).

The registry spans six model families and two providers — CNNs from
torchvision, plus vision transformers, NLP encoders, LLMs, audio and multimodal
models read directly from Hugging Face (without instantiating the model). The
default run is the recommended 30-model core set (15 CNNs + 5 ViTs + 5 NLP
encoders + 5 LLMs → 180 rows); 72 models are registered in total.

See [`dataset_generator/README.md`](dataset_generator/README.md) for usage and
the measured detector results.

```bash
cd dataset_generator
pip install -r requirements.txt
python dataset_builder.py --train
```
