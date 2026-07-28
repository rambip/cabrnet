"""CLI for downloading and preparing BirdSet audio datasets.

Usage:
    uv run python tools/download_audio_datasets.py --subset sne_train
    uv run python tools/download_audio_datasets.py --subset sne_test
    uv run python tools/download_audio_datasets.py -c configs/protomelody/sae
    uv run python tools/download_audio_datasets.py -d configs/audioprotopnet/dataset.yml
"""

from argparse import ArgumentParser
from pathlib import Path

from cabrnet.core.utils.parser import load_config
from cabrnet.datasets.birdset import BirdSetSpectroDataset

_BIRDSET_URL = "https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/data"


def _subsets_from_dataset(config_path: Path) -> tuple[Path | None, list[str]]:
    dataset_cfg = load_config(config_path)
    roots: list[Path] = []
    subsets: list[str] = []

    for split_name, split_cfg in dataset_cfg.items():
        if not isinstance(split_cfg, dict) or str(split_name).startswith("_"):
            continue
        if split_cfg.get("module") != "cabrnet.datasets.birdset":
            continue
        params = split_cfg.get("params", {})
        root = params.get("root")
        if root is not None:
            roots.append(Path(root))
        subset = params.get("subset")
        if subset is None:
            continue
        values = [subset] if isinstance(subset, str) else list(subset)
        subsets.extend(str(value) for value in values)

    unique_roots = list(dict.fromkeys(roots))
    if len(unique_roots) > 1:
        raise ValueError(f"Config uses multiple BirdSet roots: {unique_roots}. Pass --root explicitly.")
    return (unique_roots[0] if unique_roots else None), list(dict.fromkeys(subsets))


def main() -> None:
    parser = ArgumentParser(description="Download and prepare BirdSet audio dataset")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--config-dir",
        "-c",
        type=Path,
        default=None,
        metavar="/path/to/config-dir",
        help="Experiment configuration directory containing dataset.yml.",
    )
    source.add_argument(
        "--dataset",
        "-d",
        type=Path,
        default=None,
        metavar="/path/to/dataset.yml",
        help="Dataset configuration file. Mutually exclusive with --config-dir.",
    )
    parser.add_argument(
        "--root",
        "-r",
        default=None,
        help="Root directory for data (default: data/BirdSet)",
    )
    source.add_argument(
        "--subset",
        "-s",
        action="append",
        choices=[*BirdSetSpectroDataset.SUBSETS, "all"],
        metavar="SUBSET",
        dest="subsets",
        help=f"Subset to prepare (repeatable). Use 'all' for everything. Available: {list(BirdSetSpectroDataset.SUBSETS)}",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=["wav", "flac", "ogg"],
        default="wav",
        help="Audio format for extracted clips (default: wav)",
    )
    parser.add_argument(
        "--base-url",
        default=_BIRDSET_URL,
        help="Base URL for downloading shards and metadata",
    )
    parser.add_argument(
        "--max-samples-per-class",
        "-m",
        type=int,
        default=None,
        metavar="N",
        help="Stop extracting clips for a class once N clips containing it are saved (default: no limit)",
    )
    args = parser.parse_args()

    config_root, config_subsets = (None, [])
    if args.config_dir is not None:
        if not args.config_dir.is_dir():
            parser.error(f"--config-dir must be a directory, got {args.config_dir}")
        dataset_path = args.config_dir / "dataset.yml"
        config_root, config_subsets = _subsets_from_dataset(dataset_path)
    elif args.dataset is not None:
        if not args.dataset.is_file():
            parser.error(f"--dataset must be a file, got {args.dataset}")
        config_root, config_subsets = _subsets_from_dataset(args.dataset)

    root = Path(args.root) if args.root is not None else (config_root or Path("data/BirdSet"))
    subsets = args.subsets or config_subsets
    if not subsets:
        parser.error("No BirdSet subsets found in config")

    subset = "all" if "all" in subsets else (subsets[0] if len(subsets) == 1 else subsets)
    BirdSetSpectroDataset.prepare(
        root,
        subset,
        base_url=args.base_url,
        clip_format=args.format,
        max_samples_per_class=args.max_samples_per_class,
    )


if __name__ == "__main__":
    main()
