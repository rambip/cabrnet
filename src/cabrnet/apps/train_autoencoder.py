"""Train a ProtoMelody sparse autoencoder from cached feature tuples."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path
from shutil import copytree, rmtree
from typing import Any

import torch
from loguru import logger
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.utils.feature_cache import FeatureCacheDataset
from cabrnet.core.utils.parser import load_config
from cabrnet.core.utils.save import save_checkpoint

description = "train an autoencoder (only for ProtoMelody for now)"


def create_parser(parser: ArgumentParser | None = None) -> ArgumentParser:
    """Creates the autoencoder-training parser.

    Args:
        parser (ArgumentParser | None, optional): Parent parser. Default: None.

    Returns:
        Autoencoder-training parser.
    """
    parser = parser or ArgumentParser(description)
    parser.add_argument("-c", "--config-dir", type=Path, required=True)
    parser.add_argument("-i", "--input-dir", type=Path, required=True)
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument("-r", "--resume-from", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _autoencoder(model: CaBRNet) -> Any:
    """Returns the sole add-on implementing the autoencoder training interface.

    Args:
        model (CaBRNet): Configured full ProtoMelody model.

    Returns:
        Configured autoencoder head.
    """
    required_attributes = (
        "encoder",
        "decoder",
        "loss",
        "epilogue",
        "_training_batch_hook",
        "_training_epoch_start_hook",
    )
    heads = [
        module for module in model.modules() if all(hasattr(module, attribute) for attribute in required_attributes)
    ]
    if len(heads) != 1:
        raise ValueError(f"Expected exactly one autoencoder add-on, found {len(heads)}.")
    return heads[0]


def _save(
    directory: Path,
    model: CaBRNet,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    best_loss: float,
    config_dir: Path,
    device: str,
) -> None:
    """Saves a full-model handoff state and optional resumable optimizer state.

    Args:
        directory (Path): Target checkpoint directory.
        model (CaBRNet): Full ProtoMelody model.
        optimizer (Optimizer | None, optional): Autoencoder optimizer. Default: None.
        epoch (int): Completed epoch index.
        best_loss (float): Best validation loss so far.
        config_dir (Path): Source configuration directory.
        device (str): Training device.
    """
    save_checkpoint(
        directory_path=directory,
        model=model,
        model_arch=config_dir / "model_arch.yml",
        optimizer_mngr=None,
        training_config=config_dir / "training.yml",
        dataset_config=config_dir / "dataset.yml",
        projection_info=None,
        epoch=epoch,
        seed=None,
        device=device,
        stats={"best_loss": best_loss},
    )
    if optimizer is not None:
        torch.save(
            {"epoch": epoch, "best_loss": best_loss, "optimizer": optimizer.state_dict()},
            directory / "training_state.pth",
        )


def _safe_save(
    target: Path,
    model: CaBRNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_loss: float,
    config_dir: Path,
    device: str,
) -> None:
    """Replaces a checkpoint directory without exposing a partial checkpoint.

    Args:
        target (Path): Checkpoint directory to replace.
        model (CaBRNet): Full ProtoMelody model.
        optimizer (Optimizer): Autoencoder optimizer.
        epoch (int): Completed epoch index.
        best_loss (float): Best validation loss so far.
        config_dir (Path): Source configuration directory.
        device (str): Training device.
    """
    backup = target.with_name(f".{target.name}.backup")
    rmtree(backup, ignore_errors=True)
    if target.exists():
        copytree(target, backup)
    _save(target, model, optimizer, epoch, best_loss, config_dir, device)
    rmtree(backup, ignore_errors=True)


def _loss(
    head: Any,
    inputs: tuple[torch.Tensor, ...],
    auxiliary_info: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float], tuple[torch.Tensor, ...]]:
    """Runs the encoder, decoder, and paired-loss interface.

    Args:
        head (Any): Autoencoder head.
        inputs (tuple[Tensor, ...]): Batched input components.
        auxiliary_info (dict[str, Any]): Model-specific auxiliary configuration.

    Returns:
        Total loss, scalar statistics, and sparse input codes.
    """
    codes = tuple(head.encoder(component) for component in inputs)
    decoded = tuple(head.decoder.forward(code) for code in codes)
    loss, stats = head.loss(codes, decoded, inputs, **auxiliary_info)
    return loss, stats, codes


def _evaluate(
    head: Any,
    loader: DataLoader,
    device: str,
    auxiliary_info: dict[str, Any],
) -> dict[str, float]:
    """Returns mean validation statistics.

    Args:
        head (Any): Autoencoder head.
        loader (DataLoader): Validation cache loader.
        device (str): Evaluation device.
        auxiliary_info (dict[str, Any]): Model-specific auxiliary configuration.

    Returns:
        Mean validation statistics.
    """
    head.eval()
    totals: dict[str, float] = {}
    count = 0
    with torch.inference_mode():
        for inputs, _ in loader:
            inputs = tuple(component.to(device) for component in inputs)
            _, stats, _ = _loss(head, inputs, auxiliary_info)
            batch_size = inputs[0].shape[0]
            for name, value in stats.items():
                totals[name] = totals.get(name, 0.0) + value * batch_size
            count += batch_size
    return {name: value / count for name, value in totals.items()}


def execute(args: Namespace) -> None:
    """Trains the configured autoencoder and exports complete model states.

    Args:
        args (Namespace): Parsed command-line arguments.
    """
    config_dir: Path = args.config_dir
    config = load_config(config_dir / "training.yml")
    output_dir: Path = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and args.resume_from is None and not args.overwrite:
        raise FileExistsError(f"{output_dir} is not empty; use --overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)

    model = CaBRNet.build_from_config(config_dir / "model_arch.yml").to(args.device)
    head = _autoencoder(model)
    train_loader = DataLoader(
        FeatureCacheDataset(args.input_dir / "feat_train", in_memory=config.get("cache_in_memory", False)),
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config.get("num_workers", 0),
        pin_memory=config.get("pin_memory", False),
    )
    val_loader = DataLoader(
        FeatureCacheDataset(args.input_dir / "feat_val", in_memory=config.get("cache_in_memory", False)),
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config.get("num_workers", 0),
        pin_memory=config.get("pin_memory", False),
    )
    optimizer = torch.optim.Adam(
        head.parameters(), lr=config["optimizer"]["lr"], weight_decay=config["optimizer"].get("weight_decay", 0.0)
    )
    start_epoch, best_loss = 0, float("inf")
    if args.resume_from is not None:
        model.load_state_dict(torch.load(args.resume_from / "model_state.pth", map_location="cpu", weights_only=True))
        state_path = args.resume_from / "training_state.pth"
        if not state_path.exists():
            state_path = args.resume_from / "autoencoder_state.pth"
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best_loss = state["epoch"] + 1, state["best_loss"]

    auxiliary_info: dict[str, object] = config.get("auxiliary_info", {})
    writer = SummaryWriter(output_dir / "tensorboard_logs")
    for epoch in range(start_epoch, config["num_epochs"]):
        model.train()
        model.extractor.eval()
        head._training_epoch_start_hook()
        train_totals: dict[str, float] = {}
        count = 0
        for inputs, _ in tqdm(train_loader, desc=f"Epoch {epoch}", disable=not args.verbose):
            inputs = tuple(component.to(args.device) for component in inputs)
            optimizer.zero_grad()
            loss, stats, codes = _loss(head, inputs, auxiliary_info)
            loss.backward()
            optimizer.step()
            head._training_batch_hook(tuple(code.detach() for code in codes))
            batch_size = inputs[0].shape[0]
            for name, value in stats.items():
                train_totals[name] = train_totals.get(name, 0.0) + value * batch_size
            count += batch_size
        train_stats = {name: value / count for name, value in train_totals.items()}
        train_stats["dead_fraction"] = head.dead_fraction().item()
        val_stats = _evaluate(head, val_loader, args.device, auxiliary_info)
        for name, value in train_stats.items():
            writer.add_scalar(f"train/{name}", value, epoch)
        for name, value in val_stats.items():
            writer.add_scalar(f"val/{name}", value, epoch)
        val_loss = val_stats["loss"]
        if val_loss < best_loss:
            best_loss = val_loss
            _safe_save(
                output_dir / "best",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_loss=best_loss,
                config_dir=config_dir,
                device=args.device,
            )
        _safe_save(
            output_dir / "latest",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_loss=best_loss,
            config_dir=config_dir,
            device=args.device,
        )
        logger.info(
            f"Epoch {epoch}: train loss={train_stats['loss']:.6f}, aux={train_stats['aux_loss']:.6f}, "
            f"dead={train_stats['dead_fraction']:.2%}; validation loss={val_loss:.6f}, "
            f"aux={val_stats['aux_loss']:.6f}, dead={val_stats['dead_fraction']:.2%}"
        )
    writer.close()
    best_state = torch.load(output_dir / "best" / "model_state.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best_state)
    epilogue_stats = head.epilogue(val_loader, args.device)
    logger.info(f"Autoencoder epilogue: {epilogue_stats}")
    _save(output_dir / "final", model, None, config["num_epochs"], best_loss, config_dir, args.device)
