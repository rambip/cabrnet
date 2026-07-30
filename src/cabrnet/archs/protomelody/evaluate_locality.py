"""Measure the temporal locality of normalized ProtoNote activations."""

from __future__ import annotations

import csv
import json
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.archs.protomelody.model import ForwardOutput, ProtoMelody
from cabrnet.core.audio.datasets import LabeledSpectroDataset
from cabrnet.core.utils.data import DatasetManager, get_dataloader_indices


def create_parser() -> ArgumentParser:
    """Creates the locality-evaluation parser.

    Returns:
        Parser for locality evaluation.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-arch", type=Path, required=True, help="ProtoMelody model architecture YAML file")
    parser.add_argument("--model-state", type=Path, required=True, help="Full ProtoMelody state dictionary")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset YAML file with exactly one test set")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="Directory for locality artifacts")
    parser.add_argument(
        "--delta-t-ms", type=float, required=True, help="Perturbation displacement from T/4 in milliseconds"
    )
    parser.add_argument(
        "--num-attacks", type=int, required=True, help="Independent random source attacks per test sample"
    )
    parser.add_argument(
        "--gaussian-duration-ms",
        type=float,
        default=250.0,
        help="Gaussian envelope standard deviation in milliseconds. Default: 250.",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device. Default: cuda:0")
    parser.add_argument("--seed", type=int, default=0, help="Random seed. Default: 0")
    return parser


def _frame_at_fraction(width: int, fraction: float) -> int:
    """Returns the nearest frame to a fractional position.

    Args:
        width (int): Number of frames.
        fraction (float): Position expressed as a fraction of the frame grid.

    Returns:
        Valid frame index.
    """
    return round((width - 1) * fraction)


def _shifted_gaussian_source(source: Tensor, target: Tensor, target_frame: int, duration_frames: float) -> Tensor:
    """Centers a Gaussian-masked source spectrogram at one target frame.

    Args:
        source (Tensor): Complex source STFT shaped ``(F, T)``.
        target (Tensor): Complex target STFT shaped ``(F, T)``.
        target_frame (int): Target frame receiving the source center.
        duration_frames (float): Gaussian standard deviation in STFT frames.

    Returns:
        Zero-padded complex perturbation shaped like ``target``.
    """
    if source.shape != target.shape:
        raise ValueError(
            f"Source and target STFTs must share a shape, got {tuple(source.shape)} and {tuple(target.shape)}."
        )
    if duration_frames <= 0:
        raise ValueError("Gaussian duration must be positive.")

    source_center = _frame_at_fraction(source.shape[-1], 0.5)
    frames = torch.arange(source.shape[-1], device=source.device, dtype=source.real.dtype)
    envelope = torch.exp(-0.5 * ((frames - source_center) / duration_frames).square())
    source = source * envelope.unsqueeze(0)

    shift = target_frame - source_center
    source_start = max(0, -shift)
    target_start = max(0, shift)
    length = min(source.shape[-1] - source_start, target.shape[-1] - target_start)
    perturbation = torch.zeros_like(target)
    if length > 0:
        perturbation[:, target_start : target_start + length] = source[:, source_start : source_start + length]
    return perturbation


def _model_inputs(stfts: list[Tensor], transform: Callable[[Tensor], Tensor], device: str) -> Tensor:
    """Transforms raw complex STFTs into one batch of model inputs.

    Args:
        stfts (list[Tensor]): Raw complex STFTs shaped ``(F, T)``.
        transform (Callable[[Tensor], Tensor]): Dataset image transform for one STFT.
        device (str): Device receiving the resulting batch.

    Returns:
        Model-input batch.
    """
    return torch.stack([transform(stft) for stft in stfts]).to(device)


def _normalized_notes(model: ProtoMelody, inputs: Tensor) -> Tensor:
    """Returns normalized sparse ProtoNote maps.

    Args:
        model (ProtoMelody): Loaded ProtoMelody model.
        inputs (Tensor): Model-input batch.

    Returns:
        Normalized ProtoNote maps shaped ``(B, N, T)``.
    """
    output = model(inputs)
    if not isinstance(output, ForwardOutput):
        raise TypeError(f"ProtoMelody returned {type(output).__name__}, not ForwardOutput.")
    return output.notes


def _write_artifacts(output_dir: Path, scores: Tensor, metadata: dict[str, object]) -> None:
    """Writes aggregate locality artifacts.

    Args:
        output_dir (Path): Target artifact directory.
        scores (Tensor): Mean absolute perturbation score per ProtoNote.
        metadata (dict[str, object]): Evaluation metadata.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"scores": scores.cpu(), "metadata": metadata}, output_dir / "locality_scores.pt")
    with (output_dir / "locality_scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["prototype_index", "mean_absolute_difference"])
        writer.writerows((index, score) for index, score in enumerate(scores.tolist()))
    with (output_dir / "metadata.json").open("w") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)


def execute(args: Namespace) -> None:
    """Runs ProtoNote temporal-locality evaluation.

    Args:
        args (Namespace): Parsed command-line arguments.
    """
    if args.num_attacks < 1:
        raise ValueError("--num-attacks must be positive.")
    if args.gaussian_duration_ms <= 0:
        raise ValueError("--gaussian-duration-ms must be positive.")
    if not args.model_state.is_file():
        raise FileNotFoundError(args.model_state)

    torch.manual_seed(args.seed)
    model = CaBRNet.build_from_config(args.model_arch)
    if not isinstance(model, ProtoMelody):
        raise TypeError(f"Expected a ProtoMelody model, got {type(model).__name__}.")
    model.load_state_dict(torch.load(args.model_state, map_location="cpu", weights_only=True))
    model.eval().to(args.device)

    dataloaders = DatasetManager.get_dataloaders(args.dataset)
    test_sets = DatasetManager.test_set_names(dataloaders)
    if len(test_sets) != 1:
        raise ValueError(f"Expected exactly one configured test set, got {test_sets}.")
    test_name = test_sets[0]
    raw_loader = dataloaders[f"{test_name}_raw"]
    if not isinstance(raw_loader, DataLoader):
        raise TypeError(f"Expected a DataLoader for {test_name}_raw.")
    transform = DatasetManager.get_dataset_transform(args.dataset, test_name)
    if transform is None:
        raise ValueError(f"Test set {test_name} must define a transform for ProtoMelody inputs.")

    raw_dataset = raw_loader.dataset
    if not isinstance(raw_dataset, LabeledSpectroDataset):
        raise TypeError(f"Expected a LabeledSpectroDataset, got {type(raw_dataset).__name__}.")
    source_dataset_indices = torch.as_tensor(get_dataloader_indices(raw_loader), dtype=torch.long)
    hop_time = raw_dataset.spectro_config.hop_time
    duration_frames = args.gaussian_duration_ms / (1000 * hop_time)
    score_sum: Tensor | None = None
    count = 0
    target_stft_frame: int | None = None
    note_frame: int | None = None

    with torch.inference_mode():
        for targets, _ in tqdm(raw_loader, desc="Evaluating locality"):
            if not torch.is_complex(targets) or targets.ndim != 3:
                raise ValueError(f"Expected complex STFT batch shaped (B, F, T), got {tuple(targets.shape)}.")
            target_frame = _frame_at_fraction(targets.shape[-1], 0.25)
            reference_notes = _normalized_notes(model, _model_inputs(list(targets), transform, args.device))
            feature_frame = _frame_at_fraction(reference_notes.shape[-1], 0.25)
            reference = reference_notes[:, :, feature_frame]
            target_stft_frame = target_frame
            note_frame = feature_frame
            attack_frame = target_frame + round(args.delta_t_ms / (1000 * hop_time))

            for _ in range(args.num_attacks):
                source_positions = torch.randint(len(source_dataset_indices), (targets.shape[0],))
                sources = [raw_dataset[int(source_dataset_indices[index])][0] for index in source_positions]
                altered = [
                    target + _shifted_gaussian_source(source, target, attack_frame, duration_frames)
                    for source, target in zip(sources, targets, strict=True)
                ]
                altered_notes = _normalized_notes(model, _model_inputs(altered, transform, args.device))
                difference = (altered_notes[:, :, feature_frame] - reference).abs().sum(dim=0).cpu()
                score_sum = difference if score_sum is None else score_sum + difference
                count += targets.shape[0]

    if score_sum is None or count == 0 or target_stft_frame is None or note_frame is None:
        raise ValueError("The test set is empty.")
    scores = score_sum / count
    metadata: dict[str, object] = {
        "dataset": str(args.dataset),
        "test_set": test_name,
        "model_arch": str(args.model_arch),
        "model_state": str(args.model_state),
        "num_samples": len(source_dataset_indices),
        "num_attacks_per_sample": args.num_attacks,
        "num_measurements": count,
        "delta_t_ms": args.delta_t_ms,
        "gaussian_duration_ms": args.gaussian_duration_ms,
        "target_stft_frame": target_stft_frame,
        "target_note_frame": note_frame,
        "seed": args.seed,
    }
    _write_artifacts(args.output_dir, scores, metadata)


if __name__ == "__main__":
    execute(create_parser().parse_args())
