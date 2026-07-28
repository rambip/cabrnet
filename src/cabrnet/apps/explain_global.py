import csv
from argparse import ArgumentParser, Namespace
from pathlib import Path

import torch
from loguru import logger

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.utils.data import DatasetManager
from cabrnet.core.utils.exceptions import ArgumentError
from cabrnet.core.utils.parser import load_config
from cabrnet.core.utils.save import load_projection_info, safe_copy
from cabrnet.core.visualization.depictor import ProtoDepictor

description = "explains the global behaviour of a CaBRNet model"


def create_parser(parser: ArgumentParser | None = None) -> ArgumentParser:
    r"""Creates the argument parser for explaining the global behaviour of a CaBRNet model.

    Args:
        parser (ArgumentParser, optional): Parent parser (if any). Default: None.

    Returns:
        The parser itself.
    """
    if parser is None:
        parser = ArgumentParser(description)
    parser = CaBRNet.create_parser(parser)
    parser = DatasetManager.create_parser(parser)
    parser = ProtoDepictor.create_parser(parser, mandatory_config=True)
    parser.add_argument(
        "-p",
        "--projection-info",
        type=Path,
        required=False,
        metavar="/path/to/projection/info",
        help="path to the CSV file containing the projection information",
    )
    parser.add_argument(
        "--class-indices",
        type=Path,
        metavar="/path/to/class-indices.txt",
        help="file containing whitespace-delimited output class indices to extract",
    )
    parser.add_argument(
        "-c",
        "--checkpoint-dir",
        type=Path,
        required=False,
        metavar="/path/to/checkpoint/dir",
        help="path to a checkpoint directory (alternative to --model-arch, --model-state-dict, --dataset "
        "and --projection-info)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        metavar="path/to/output/directory",
        help="path to output directory",
    )
    parser.add_argument(
        "-f",
        "--format",
        type=str,
        default="pdf",
        required=False,
        metavar="extension",
        help="output file format",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing files",
    )
    return parser


def check_args(args: Namespace) -> Namespace:
    r"""Checks the validity of the arguments and updates the namespace if necessary.

    Args:
        args (Namespace): Parsed arguments.

    Returns:
        Modified argument namespace.
    """
    if args.checkpoint_dir is not None:
        # Fetch all files from directory
        for param, name in zip(
            [args.model_arch, args.model_state_dict, args.dataset, args.projection_info],
            ["--model-arch", "--model-state-dict", "--dataset", "--projection-info"],
        ):
            if param is not None:
                raise ArgumentError(f"Cannot specify both options {name} and --checkpoint-dir")
        args.model_arch = args.checkpoint_dir / CaBRNet.DEFAULT_MODEL_CONFIG
        args.model_state_dict = args.checkpoint_dir / CaBRNet.DEFAULT_MODEL_STATE
        args.dataset = args.checkpoint_dir / DatasetManager.DEFAULT_DATASET_CONFIG
        args.projection_info = args.checkpoint_dir / CaBRNet.DEFAULT_PROJECTION_INFO

    # Check configuration completeness
    for param, name, option in zip(
        [args.model_arch, args.model_state_dict, args.dataset, args.projection_info],
        ["model configuration", "state dictionary", "dataset configuration", "projection information"],
        ["-m", "-s", "-d", "-p"],
    ):
        if param is None:
            raise ArgumentError(f"Missing {name} file (option {option}).")

    if not args.overwrite and (args.output_dir / "prototypes").exists():
        logger.warning(
            f"Output directory {(args.output_dir / 'prototypes')} is not empty. I will use the existing images."
            f"To overwrite existing results, use --overwrite option."
        )
    if args.class_indices is not None:
        class_indices_path = args.class_indices
        try:
            args.class_indices = [int(index) for index in class_indices_path.read_text().split()]
        except FileNotFoundError as error:
            raise ArgumentError(f"Class-indices file not found: {class_indices_path}") from error
        except ValueError as error:
            raise ArgumentError(
                f"Class-indices file must contain only integer indices: {class_indices_path}"
            ) from error
    return args


def execute(args: Namespace) -> None:
    r"""Explains the global behaviour of a CaBRNet model.

    Args:
        args (Namespace): Parsed arguments.

    """
    # Check and post-process options
    args = check_args(args)

    # Build model and load state dictionary
    model: CaBRNet = CaBRNet.build_from_config(config=args.model_arch, state_dict_path=args.model_state_dict)
    for module_path, weights_path in CaBRNet.parse_load_weights(args.load_weights).items():
        model.load_submodule_state_dict(module_path, torch.load(weights_path, map_location="cpu", weights_only=True))

    # Load dataset config for visualizer
    dataset_config = load_config(args.dataset)

    # Init depictor
    depictor = ProtoDepictor.build_from_config(config=args.visualization, model=model, dataset_config=dataset_config)

    # Build prototypes
    datasets, _ = DatasetManager.get_datasets_and_indices(config=args.dataset)
    projection_info = load_projection_info(args.projection_info)
    if args.overwrite or not (args.output_dir / "prototypes").exists():
        model.extract_prototypes(
            raw_dataset=datasets["projection_set"]["raw_dataset"],
            projection_info=projection_info,
            depictor=depictor,
            dir_path=args.output_dir / "prototypes",
            device=args.device,
            verbose=args.verbose,
            class_indices=args.class_indices,
        )

        # Save visualization config
        safe_copy(
            args.visualization,
            args.output_dir / "prototypes" / ProtoDepictor.DEFAULT_VISUALIZATION_CONFIG,
        )

    if args.class_indices is not None:
        with open(args.output_dir / "prototypes" / "classes.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["class_idx"])
            writer.writeheader()
            writer.writerows({"class_idx": class_idx} for class_idx in args.class_indices)

    # Generate explanation
    try:
        model.explain_global(
            prototype_dir=args.output_dir / "prototypes",
            output_dir=args.output_dir,
            output_format=args.format,
        )
    except NotImplementedError:
        logger.error("Global explanation not available for this model.")
