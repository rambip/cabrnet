# ProtoMelody training

Install the project with its optional dependencies and download the native Perch
weights:

```bash
uv sync --all-extras
uv run python tools/download_models.py --target perch_v2
```


First train the sparse autoencoder. Feature extraction writes sharded cache
payloads whose ``inputs`` entry is a tuple of reference and altered focal Perch
``(N, F, 1)`` feature maps; the autoencoder consumes those components independently.

```bash
uv run python src/cabrnet/archs/protomelody/extract_features.py \
  --config-dir configs/protomelody_debug/sae \
  --output-dir result/protomelody-sae/features \
  --device cuda:0

uv run cabrnet train_autoencoder \
  --config-dir configs/protomelody/sae \
  --input-dir result/protomelody-sae/features \
  --output-dir result/protomelody-sae/run \
  --device cuda:0
```

Then train the melody classifier:

```bash
uv run cabrnet train \
  --config-dir configs/protomelody \
  --output-dir result/protomelody \
  --load-weights extractor.add_on.sae=result/protomelody-sae/run/final/model_state.pth \
  --device cuda:0
```
