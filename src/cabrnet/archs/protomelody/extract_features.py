"""Extract focal ProtoMelody feature pairs for sparse-autoencoder training."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sized
from pathlib import Path
from typing import cast

import torch
from loguru import logger
from torch import Tensor, nn
from tqdm import tqdm

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.archs.protomelody.focal_features import FocalFeaturePairExtractor
from cabrnet.core.utils.data import DatasetManager
from cabrnet.core.utils.feature_cache import save_feature_shard
from cabrnet.core.utils.parser import load_config

description = "extract focal ProtoMelody feature pairs for autoencoder training"


def create_parser(parser: ArgumentParser | None = None) -> ArgumentParser:
    """Creates the ProtoMelody feature-extraction parser.

    Args:
        parser (ArgumentParser | None, optional): Parent parser. Default: None.

    Returns:
        Feature-extraction parser.
    """
    standalone = parser is None
    parser = parser or ArgumentParser(description=description)
    parser.add_argument("-c", "--config-dir", type=Path, required=True)
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument("--num-passes", type=int, help="Override extract.yml num_passes")
    if standalone:
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _flush(directory: Path, shard_index: int, inputs: list[list[Tensor]], labels: list[Tensor]) -> None:
    """Writes accumulated focal features as one shard.

    Args:
        directory (Path): Target cache split directory.
        shard_index (int): Target shard index.
        inputs (list[list[Tensor]]): Accumulated focal input batches.
        labels (list[Tensor]): Accumulated label batches.
    """
    save_feature_shard(
        directory / f"shard-{shard_index:06d}.pt",
        tuple(torch.cat(parts) for parts in inputs),
        torch.cat(labels),
    )


def execute(args: Namespace) -> None:
    """Builds and runs the configured ProtoMelody focal feature extractor.

    Args:
        args (Namespace): Parsed command-line arguments.
    """
    config_dir: Path = args.config_dir
    extract_config = load_config(config_dir / "extract.yml")
    num_passes = args.num_passes if args.num_passes is not None else extract_config["num_passes"]
    shard_size = extract_config["shard_size"]
    if num_passes < 1 or shard_size < 1:
        raise ValueError("extract.yml num_passes and shard_size must be positive.")
    model = CaBRNet.build_from_config(config_dir / "model_arch.yml").eval().to(args.device)
    convnet = model.extractor.convnet
    if not isinstance(convnet, nn.Module):
        raise TypeError("ProtoMelody extractor convnet must be a torch module.")
    focal_extractor = (
        FocalFeaturePairExtractor(convnet, **extract_config["focal_feature_extractor"]).eval().to(args.device)
    )
    dataloaders = DatasetManager.get_dataloaders(config=config_dir / "dataset.yml")
    for split in ("feat_train", "feat_val"):
        directory = args.output_dir / split
        if directory.exists() and any(directory.iterdir()) and not args.overwrite:
            raise FileExistsError(f"{directory} is not empty; use --overwrite to replace it.")
        if args.overwrite:
            for path in directory.glob("shard-*.pt") if directory.exists() else ():
                path.unlink()
        sample_count = len(cast(Sized, dataloaders[split].dataset))
        logger.info(f"Extracting {sample_count * num_passes} focal pairs over {sample_count} {split} samples.")
        shard_index = 0
        with torch.inference_mode():
            for pass_index in range(num_passes):
                parts: list[list[Tensor]] | None = None
                labels: list[Tensor] = []
                count = 0
                for stft, label in tqdm(
                    dataloaders[split],
                    desc=f"Extracting {split}, pass {pass_index + 1}/{num_passes}",
                    disable=not args.verbose,
                ):
                    features, label = focal_extractor(stft.to(args.device), label)
                    features = tuple(feature.cpu() for feature in features)
                    if parts is None:
                        parts = [[] for _ in features]
                    for accumulator, feature in zip(parts, features, strict=True):
                        accumulator.append(feature)
                    labels.append(label.cpu())
                    count += label.shape[0]
                    if count >= shard_size:
                        _flush(directory, shard_index, parts, labels)
                        shard_index += 1
                        parts, labels, count = None, [], 0
                if parts is not None:
                    _flush(directory, shard_index, parts, labels)
                    shard_index += 1


if __name__ == "__main__":
    execute(create_parser().parse_args())
