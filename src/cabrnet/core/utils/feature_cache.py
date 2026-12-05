"""Sharded tensor cache for autoencoder feature inputs."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset


class FeatureCacheDataset(Dataset[tuple[tuple[Tensor, ...], Tensor]]):
    """Reads a directory of sharded feature-tuple tensors.

    Each shard stores ``inputs`` as a tuple of tensors and ``labels`` as a
    tensor. All tensors share the leading sample dimension.

    Attributes:
        shards (list[Path]): Ordered shard paths.
        offsets (list[int]): Cumulative sample counts at shard boundaries.
    """

    def __init__(self, directory: Path, in_memory: bool = False) -> None:
        """Initializes the cache dataset.

        Args:
            directory (Path): Directory containing ``shard-*.pt`` files.
            in_memory (bool, optional): Keep every shard in memory. Lazy mode only caches the last shard,
                so shuffled access reloads a shard for almost every sample. Default: False.
        """
        self.shards = sorted(directory.glob("shard-*.pt"))
        if not self.shards:
            raise FileNotFoundError(f"No feature-cache shards found in {directory}.")
        self.offsets = [0]
        self._active_shard_index: int | None = None
        self._active_payload: dict[str, Any] | None = None
        self._payloads: list[dict[str, Any]] | None = [] if in_memory else None
        for path in self.shards:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self._validate_payload(payload, path)
            self.offsets.append(self.offsets[-1] + payload["labels"].shape[0])
            if self._payloads is not None:
                self._payloads.append(payload)

    @staticmethod
    def _validate_payload(payload: object, path: Path) -> None:
        """Validates one cache shard.

        Args:
            payload (object): Loaded cache payload.
            path (Path): Source shard path.
        """
        if not isinstance(payload, dict) or set(payload) != {"inputs", "labels"}:
            raise ValueError(f"Invalid feature-cache payload in {path}.")
        inputs, labels = payload["inputs"], payload["labels"]
        if not isinstance(inputs, tuple) or not inputs or not isinstance(labels, Tensor):
            raise ValueError(f"Invalid feature-cache tensors in {path}.")
        if not all(isinstance(component, Tensor) and component.shape[0] == labels.shape[0] for component in inputs):
            raise ValueError(f"Feature-cache tensors have inconsistent sample counts in {path}.")

    def __len__(self) -> int:
        """Returns the number of cached samples.

        Returns:
            Number of samples across all shards.
        """
        return self.offsets[-1]

    def __getitem__(self, index: int) -> tuple[tuple[Tensor, ...], Tensor]:
        """Returns one tuple of feature inputs and its label.

        Args:
            index (int): Global sample index.

        Returns:
            Feature-input tuple and class tensor.
        """
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_index = bisect_right(self.offsets, index) - 1
        if self._payloads is not None:
            payload = self._payloads[shard_index]
            local_index = index - self.offsets[shard_index]
            return tuple(component[local_index] for component in payload["inputs"]), payload["labels"][local_index]
        if self._active_shard_index != shard_index:
            payload = torch.load(self.shards[shard_index], map_location="cpu", weights_only=True)
            self._validate_payload(payload, self.shards[shard_index])
            self._active_shard_index = shard_index
            self._active_payload = payload
        assert self._active_payload is not None
        payload = self._active_payload
        local_index = index - self.offsets[shard_index]
        return tuple(component[local_index] for component in payload["inputs"]), payload["labels"][local_index]


def save_feature_shard(path: Path, inputs: tuple[Tensor, ...], labels: Tensor) -> None:
    """Saves one feature-cache shard atomically.

    Args:
        path (Path): Destination shard path.
        inputs (tuple[Tensor, ...]): Batched feature tensors.
        labels (Tensor): Batched class tensors.
    """
    if not inputs or any(component.shape[0] != labels.shape[0] for component in inputs):
        raise ValueError("All feature-cache tensors must share their leading sample dimension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save({"inputs": inputs, "labels": labels}, temporary_path)
    temporary_path.replace(path)
