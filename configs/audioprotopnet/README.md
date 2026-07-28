# AudioProtoPNet evaluation configuration

Partial `AudioProtoPNet` implementation, used for inference only (loss was not implemented).

`AudioProtoPNet` is 90% ProtoPNet, with a few modifications such as feature map upsampling, positive cosine similarity and disjoint-prototypes classification head.

To run the evals, first download the test datsets:

```bash
uv sync --extra audio --extra models
uv run python tools/download_models.py --target audioprotopnet_5_birdset_xcl
uv run python tools/download_audio_datasets.py -c configs/audioprotopnet/dataset_eval.yml
```

And then run the evals:

```bash
uv run cabrnet evaluate \
   --model-arch configs/audioprotopnet/model_arch.yml \
   --model-state-dict trained_models/audioprotopnet_5_birdset_xcl/model_state.pth \
   --dataset configs/audioprotopnet/dataset_eval.yml \
   --training configs/audioprotopnet/training.yml \
   --device cuda:0
```
