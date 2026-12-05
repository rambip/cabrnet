"""Times stage-2 (melody head) training throughput with and without on-the-fly pink-noise augmentation.

Answers: is decoding audio + adding noise + running frozen Perch every epoch affordable,
or should Perch features be cached?

The SAE encoder is untrained here (random weights, temperature calibrated on one batch):
that does not change the cost of the forward pass.

Usage:
    python experiments/protomelody/time_augmentation.py --root /marimo/data/BirdSet --subset hsn_test
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.archs.protomelody.sae import ConceptEncoder
from cabrnet.core.audio.noise import ColoredNoise
from cabrnet.core.audio.spectrogram import SpectrogramImage, Squeeze, Unsqueeze, UnsqueezeChannel
from cabrnet.core.utils.parser import load_config
from cabrnet.datasets.birdset import BirdSetSpectroDataset

REPO = Path(__file__).resolve().parents[2]


def melody_transform(augment: bool) -> nn.Module:
    """Transform chain of configs/protomelody/dataset.yml (train_set if augment else eval)."""
    layers: list[nn.Module] = [Unsqueeze()]
    if augment:
        layers.append(
            ColoredNoise(n_fft=1024, hop_length=320, width=500, color="pink", noise_ratio=3.0, probability=0.8)
        )
    layers += [
        SpectrogramImage(
            n_fft=1024, sample_rate=32000, n_bands=128, f_min=0.0, f_max=16000.0, power=1.0,
            frequency_scale="mel", mel_norm="slaney", magnitude_scale="log", amin=1.0e-5, final_scaling=0.1,
        ),
        UnsqueezeChannel(size=1),
        Squeeze(),
    ]
    return nn.Sequential(*layers)


def build_model(perch_weights: Path, calib_batch: torch.Tensor, device: str) -> CaBRNet:
    """ProtoMelody with frozen extractor; random SAE calibrated on one batch."""
    cfg = load_config(REPO / "configs/protomelody/model_arch.yml")
    cfg["extractor"]["backbone"]["weights"] = str(perch_weights)
    model = CaBRNet.build_from_config(cfg).to(device)
    for p in model.extractor.parameters():
        p.requires_grad_(False)
    enc = model.extractor.add_on.sae
    with torch.no_grad():
        feats = model.extractor.convnet(calib_batch.to(device))["convnet"]
        enc.epilogue(ConceptEncoder.forward(enc, feats))
    return model


def time_loader(model, dataset, workers: int, batch_size: int, steps: int, device: str) -> dict:
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True
    )
    opt = torch.optim.Adam(model.classifier.parameters(), lr=0.01)
    model.train()
    it = iter(loader)
    for _ in range(3):  # warm-up: worker start-up, cudnn autotune
        next(it)
    gpu_time = 0.0
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(steps):
        x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        torch.cuda.synchronize()
        g0 = time.time()
        out = model(x)
        loss, _ = model.loss(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        gpu_time += time.time() - g0
    total = time.time() - start
    del it, loader
    n = batch_size * steps
    return {"workers": workers, "end_to_end_clips_s": n / total, "gpu_step_clips_s": n / gpu_time}


def time_cached_head(model, notes: torch.Tensor, steps: int = 100) -> float:
    opt = torch.optim.Adam(model.classifier.parameters(), lr=0.01)
    active = model.classifier.active_class_indices
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(steps):
        logits = model.classifier(notes).logits[:, active]
        loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return notes.shape[0] * steps / (time.time() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/BirdSet"))
    parser.add_argument("--subset", default="hsn_test")
    parser.add_argument("--perch-weights", type=Path, default=REPO / "trained_models/perch_v2.pth")
    parser.add_argument("--workers", type=int, nargs="+", default=[4, 8, 12, 16, 19])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    kwargs = dict(n_fft=1024, win_length=640, center=False, hop_time=0.01, width=500)
    clean = BirdSetSpectroDataset(args.root, args.subset, transform=melody_transform(False), **kwargs)
    noisy = BirdSetSpectroDataset(args.root, args.subset, transform=melody_transform(True), **kwargs)

    calib = torch.stack([clean[i][0] for i in range(args.batch_size)])
    model = build_model(args.perch_weights, calib, args.device)

    for name, dataset in (("noisy", noisy), ("clean", clean)):
        for workers in args.workers:
            result = time_loader(model, dataset, workers, args.batch_size, args.steps, args.device)
            print(json.dumps({"transform": name, **result}), flush=True)

    with torch.no_grad():
        notes = model.extractor(calib.to(args.device))
    print(json.dumps({"transform": "cached_notes", "head_only_clips_s": time_cached_head(model, notes)}), flush=True)


if __name__ == "__main__":
    main()
