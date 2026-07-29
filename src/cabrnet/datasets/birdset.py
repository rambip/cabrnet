"""BirdSet audio dataset for bird sound classification.

This was adapted because of flexibility and dependencies issues with the `birdset` package.
This file was largely written by chatGPT 5.6 using codex.
I did not review every line, and I take the entire responsability of this.

Data layout (all paths relative to root):
  audio/{geo}/                     raw .ogg recordings
  clips/{geo}/                     extracted 5s .wav clips (event-based)
  audio/{geo}_metadata_train_raw.parquet   upstream raw metadata with detected_events
  audio/{geo}_metadata_test_5s.parquet     pre-segmented test clip metadata
  audio/{geo}_clips_index.parquet          generated index for extracted clips

Call BirdSetSpectroDataset.prepare(root, subset) before first use.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd
import torch
import torchaudio
from loguru import logger
from torch import Tensor

from cabrnet.core.audio.datasets import LabeledSpectroDataset
from cabrnet.core.utils.data import SampleMetadata
from cabrnet.datasets.birdset_classes import (
    BIRD_NAMES_AMAZON_BASIN,
    BIRD_NAMES_COLUMBIA_COSTA_RICA,
    BIRD_NAMES_HAWAII,
    BIRD_NAMES_HIGH_SIERRAS,
    BIRD_NAMES_NIPS4BPLUS,
    BIRD_NAMES_POWDERMILL_NATURE,
    BIRD_NAMES_SAPSUCKER,
    BIRD_NAMES_SIERRA_NEVADA,
    BIRD_NAMES_XENOCANTO,
    BIRD_NAMES_XENOCANTO_M,
)

EBIRD_CODE_TO_IDX = {code: idx for idx, code in enumerate(BIRD_NAMES_XENOCANTO)}
NUM_XENOCANTO_CLASSES = len(BIRD_NAMES_XENOCANTO)
_XCM_CLASS_INDICES = tuple(sorted(EBIRD_CODE_TO_IDX[code] for code in BIRD_NAMES_XENOCANTO_M))


_DECLARED_CLASS_CODES = {
    "SNE": BIRD_NAMES_SIERRA_NEVADA,
    "PER": BIRD_NAMES_AMAZON_BASIN,
    "NES": BIRD_NAMES_COLUMBIA_COSTA_RICA,
    "UHH": BIRD_NAMES_HAWAII,
    "HSN": BIRD_NAMES_HIGH_SIERRAS,
    "NBP": BIRD_NAMES_NIPS4BPLUS,
    "POW": BIRD_NAMES_POWDERMILL_NATURE,
    "SSW": BIRD_NAMES_SAPSUCKER,
    "XCM": BIRD_NAMES_XENOCANTO_M,
    "XCL": BIRD_NAMES_XENOCANTO,
}

_SAMPLE_RATE = 32_000
_CLIP_DURATION = 5.0


def _as_list(value: object) -> list:
    """Normalizes a scalar or array-like Parquet value to a Python list.

    Args:
        value (object): Value read from Parquet metadata.

    Returns:
        Normalized Python list.
    """
    if value is None:
        return []
    if isinstance(value, str):
        if value == "":
            return []
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    if value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return []
    return [value]


@dataclass(frozen=True)
class _SubsetSpec:
    """Resolved BirdSet geography, split, and optional light-sampling limit."""

    geo: str
    split: str  # "train" | "train_raw" | "test"
    light_size: int | None = None  # None = full dataset; int = random sample of this size


# Geos with both train and test splits
_KNOWN_GEOS = ("SNE", "PER", "NES", "UHH", "HSN", "NBP", "POW", "SSW")
# XCM/XCL have train only (no test shards)
_KNOWN_TRAIN_GEOS = (*_KNOWN_GEOS, "XCM", "XCL")


def _random_window(t_start: float, t_end: float, total_duration: float, context: float = 8.0) -> tuple[float, float]:
    """Selects a random clip window centered near an event.

    Args:
        t_start (float): Event start time.
        t_end (float): Event end time.
        total_duration (float): Recording duration.
        context (float, optional): Candidate-window duration. Default: 8.0.

    Returns:
        Clip start and end times.
    """
    center = (t_start + t_end) / 2.0
    ws_min = max(0.0, center - context / 2.0)
    ws_max = min(total_duration - _CLIP_DURATION, center + context / 2.0 - _CLIP_DURATION)
    ws_max = max(ws_min, ws_max)
    ws = random.uniform(ws_min, ws_max)
    return ws, ws + _CLIP_DURATION


def _slide_windows(t_start: float, t_end: float, total_duration: float) -> list[tuple[float, float]]:
    """Generates non-overlapping clip windows covering one event.

    Args:
        t_start (float): Event start time.
        t_end (float): Event end time.
        total_duration (float): Recording duration.

    Returns:
        Clip start and end times.
    """
    windows = []
    t = t_start
    while t < t_end:
        windows.append((t, min(t + _CLIP_DURATION, total_duration)))
        t += _CLIP_DURATION
    return windows


def _overlaps(interval: tuple[float, float], existing_intervals: list[tuple[float, float]]) -> bool:
    """Returns whether an interval intersects a previously selected interval.

    Args:
        interval (tuple[float, float]): Candidate start and end times.
        existing_intervals (list[tuple[float, float]]): Already selected intervals.

    Returns:
        Whether the candidate overlaps an existing interval.
    """
    start, end = interval
    return any(start < existing_end and existing_start < end for existing_start, existing_end in existing_intervals)


def _extract_segment(waveform: Tensor, t_start: float) -> Tensor:
    """Extracts one fixed-duration waveform segment, padding at the end.

    Args:
        waveform (Tensor): Source waveform.
        t_start (float): Segment start time.

    Returns:
        Fixed-duration waveform segment.
    """
    start = int(t_start * _SAMPLE_RATE)
    n = int(_CLIP_DURATION * _SAMPLE_RATE)
    if start + n <= waveform.shape[1]:
        return waveform[:, start : start + n]
    segment = torch.zeros(waveform.shape[0], n)
    available = waveform.shape[1] - start
    if available > 0:
        segment[:, :available] = waveform[:, start:]
    return segment


def _save_clip(path: Path, waveform: Tensor, sample_rate: int, fmt: str) -> None:
    """Writes a waveform clip in the requested format.

    Args:
        path (Path): Destination path.
        waveform (Tensor): Waveform to save.
        sample_rate (int): Audio sample rate.
        fmt (str): Audio format.
    """
    if fmt == "ogg":
        import soundfile as sf

        # soundfile expects (samples,) for mono or (samples, channels) for multi-channel
        audio = waveform.float().numpy().T  # (C, T) -> (T, C)
        if audio.shape[1] == 1:
            audio = audio[:, 0]  # (T, 1) -> (T,)
        sf.write(str(path.absolute()), audio, sample_rate, format="OGG", subtype="VORBIS")
    else:
        torchaudio.save(path, waveform, sample_rate)


def _download_file(url: str, dest: Path) -> None:
    """Downloads one file atomically, resuming an interrupted partial download.

    Args:
        url (str): Source URL.
        dest (Path): Destination path.
    """
    import requests
    from tqdm import tqdm

    if dest.exists():
        logger.info(f"{dest.name} already exists, skipping")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(f"{dest.suffix}.part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    logger.info(f"Resuming {url} at byte {offset}" if offset else f"Downloading {url}")
    response = requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=(10, 60))
    response.raise_for_status()

    if offset and response.status_code != 206:
        logger.warning(f"Server did not honor the range request for {dest.name}; restarting download.")
        offset = 0
    total = offset + int(response.headers.get("content-length", 0))
    mode = "ab" if offset else "wb"
    with (
        partial.open(mode) as file,
        tqdm(
            total=total or None,
            initial=offset,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as progress,
    ):
        for chunk in response.iter_content(8192):
            if chunk:
                file.write(chunk)
                progress.update(len(chunk))
    if total and partial.stat().st_size != total:
        raise OSError(f"Incomplete download for {dest.name}; rerun the command to resume it.")
    partial.replace(dest)


def _extract_tarball(tar_path: Path, dest_dir: Path) -> None:
    """Extracts audio files from a downloaded tarball.

    Args:
        tar_path (Path): Source archive.
        dest_dir (Path): Extraction directory.
    """
    import tarfile

    with tarfile.open(tar_path, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        if members and (dest_dir / Path(members[0].name).name).exists():
            logger.info(f"{tar_path.name} already extracted, skipping")
            return
        logger.info(f"Extracting {tar_path.name}")
        for member in members:
            member.name = Path(member.name).name
            tar.extract(member, path=dest_dir)


def _download_and_extract_tarball(url: str, tar_path: Path, dest_dir: Path) -> None:
    """Downloads and extracts one shard, retrying once after archive corruption.

    Args:
        url (str): Source archive URL.
        tar_path (Path): Local archive path.
        dest_dir (Path): Destination directory for extracted audio files.
    """
    import tarfile

    for attempt in range(2):
        _download_file(url, tar_path)
        try:
            _extract_tarball(tar_path, dest_dir)
            return
        except (EOFError, OSError, tarfile.TarError) as error:
            if attempt:
                raise
            logger.warning(f"Discarding corrupt archive {tar_path.name}: {error}")
            tar_path.unlink(missing_ok=True)
            tar_path.with_suffix(f"{tar_path.suffix}.part").unlink(missing_ok=True)


class BirdSetSpectroDataset(LabeledSpectroDataset):
    """BirdSet spectrogram dataset with multi-label support.

    Always returns one-hot encoded label tensors.
    """

    _LIGHT_SIZE = 3000

    SUBSETS: dict[str, _SubsetSpec] = {
        **{f"{geo.lower()}_train": _SubsetSpec(geo, "train") for geo in _KNOWN_TRAIN_GEOS},
        **{f"{geo.lower()}_train_raw": _SubsetSpec(geo, "train_raw") for geo in _KNOWN_TRAIN_GEOS},
        **{f"{geo.lower()}_train_light": _SubsetSpec(geo, "train", light_size=3000) for geo in _KNOWN_TRAIN_GEOS},
        **{f"{geo.lower()}_test": _SubsetSpec(geo, "test") for geo in _KNOWN_GEOS},
        **{f"{geo.lower()}_test_light": _SubsetSpec(geo, "test", light_size=3000) for geo in _KNOWN_GEOS},
    }

    # --- directory / file structure ---

    @classmethod
    def audio_dir(cls, root: Path, geo: str) -> Path:
        """Returns the raw-audio directory for one geography.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root.
            geo (str): Geography code.

        Returns:
            Raw-audio directory.
        """
        return root / "audio" / geo

    @classmethod
    def clips_dir(cls, root: Path, geo: str) -> Path:
        """Returns the extracted-clips directory for one geography.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root.
            geo (str): Geography code.

        Returns:
            Extracted-clips directory.
        """
        return root / "clips" / geo

    @classmethod
    def clips_index_path(cls, root: Path, geo: str) -> Path:
        """Returns the extracted-clips index path.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root.
            geo (str): Geography code.

        Returns:
            Clip-index Parquet path.
        """
        return root / "audio" / f"{geo}_clips_index.parquet"

    @classmethod
    def clips_meta_path(cls, root: Path, geo: str) -> Path:
        """Returns the extracted-clips metadata path.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root.
            geo (str): Geography code.

        Returns:
            Clip metadata JSON path.
        """
        return root / "audio" / f"{geo}_clips_index.meta.json"

    @classmethod
    def raw_metadata_path(cls, root: Path, geo: str) -> Path:
        """Returns the raw-training metadata path.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root.
            geo (str): Geography code.

        Returns:
            Raw metadata Parquet path.
        """
        return root / "audio" / f"{geo}_metadata_train_raw.parquet"

    @classmethod
    def test_metadata_path(cls, root: Path, geo: str) -> Path:
        """Returns the test metadata path.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root.
            geo (str): Geography code.

        Returns:
            Test metadata Parquet path.
        """
        return root / "audio" / f"{geo}_metadata_test_5s.parquet"

    @classmethod
    def get_declared_class_indices(cls, subset: str | list[str]) -> list[int]:
        """Returns the stable benchmark class vocabulary for one or more subsets.

        Args:
            cls (type): Dataset class.
            subset (str | list[str]): BirdSet subset names.

        Returns:
            Sorted XCL output indices.
        """
        indices: set[int] = set()
        for spec in cls._resolve_subsets(subset):
            try:
                codes = _DECLARED_CLASS_CODES[spec.geo]
            except KeyError as error:
                raise NotImplementedError(
                    f"The declared BirdSet vocabulary for {spec.geo} is not configured yet."
                ) from error
            indices.update(EBIRD_CODE_TO_IDX[code] for code in codes)
        return sorted(indices)

    # --- prepare (download + extract) ---

    @classmethod
    def prepare(
        cls,
        root: Path | str,
        subset: str | list[str],
        base_url: str,
        clip_format: str = "flac",
        max_samples_per_class: int | None = None,
    ) -> None:
        """Download audio shards and extract event-based clips for one or more subsets.

        Args:
            cls (type): Dataset class.
            root (Path | str): Dataset root directory.
            subset (str | list[str]): Subset name, list of names, or "all".
            base_url (str): Base URL for downloading shards and metadata.
            clip_format (str, optional): Audio format for extracted clips. Default: flac.
            max_samples_per_class (int | None, optional): If set, stop extracting clips for a class once this
                many clips containing it have been saved. Clips with multiple species
                count toward all their classes simultaneously. Default: None.

        """
        if clip_format not in ("wav", "flac", "ogg"):
            raise ValueError(f"clip_format must be 'wav', 'flac', or 'ogg', got '{clip_format}'")
        root = Path(root)
        if subset == "all":
            subset = list(cls.SUBSETS)
        for spec in cls._resolve_subsets(subset):
            if spec.split in ("train", "train_raw"):
                cls._prepare_train(
                    root,
                    spec.geo,
                    base_url=base_url,
                    extract_clips=spec.split == "train",
                    clip_format=clip_format,
                    max_samples_per_class=max_samples_per_class,
                )
            else:
                cls._prepare_test(root, spec.geo, base_url=base_url)

    @classmethod
    def _prepare_train(
        cls,
        root: Path,
        geo: str,
        *,
        base_url: str,
        extract_clips: bool,
        clip_format: str = "wav",
        max_samples_per_class: int | None = None,
    ) -> None:
        """Downloads raw training recordings and optionally extracts clips.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root directory.
            geo (str): Geography code.
            base_url (str): Shard download base URL.
            extract_clips (bool): Whether to generate event clips.
            clip_format (str, optional): Extracted audio format. Default: wav.
            max_samples_per_class (int | None, optional): Per-class clip cap. Default: None.
        """
        import requests

        BASE = f"{base_url}/{geo}"
        audio_dir = cls.audio_dir(root, geo)
        audio_dir.mkdir(parents=True, exist_ok=True)

        shard_idx = 1
        while True:
            name = f"{geo}_train_shard_{shard_idx:04d}.tar.gz"
            path = root / "audio" / name
            try:
                _download_and_extract_tarball(f"{BASE}/{name}", path, audio_dir)
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code == 404:
                    break
                raise
            shard_idx += 1

        _download_file(f"{BASE}/{geo}_metadata_train.parquet", cls.raw_metadata_path(root, geo))

        if extract_clips:
            cls._extract_clips(root, geo, clip_format=clip_format, max_samples_per_class=max_samples_per_class)

    @classmethod
    def _prepare_test(cls, root: Path, geo: str, *, base_url: str) -> None:
        """Downloads pre-segmented test clips and metadata.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root directory.
            geo (str): Geography code.
            base_url (str): Shard download base URL.
        """
        import requests

        BASE = f"{base_url}/{geo}"
        audio_dir = cls.audio_dir(root, geo)
        audio_dir.mkdir(parents=True, exist_ok=True)

        shard_idx = 1
        while True:
            name = f"{geo}_test5s_shard_{shard_idx:04d}.tar.gz"
            path = root / "audio" / name
            try:
                _download_and_extract_tarball(f"{BASE}/{name}", path, audio_dir)
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code == 404:
                    break
                raise
            shard_idx += 1

        _download_file(f"{BASE}/{geo}_metadata_test_5s.parquet", cls.test_metadata_path(root, geo))

    @classmethod
    def _extract_clips(
        cls,
        root: Path,
        geo: str,
        clip_format: str = "wav",
        max_samples_per_class: int | None = None,
    ) -> None:
        """Extracts event-centered fixed-duration clips from training recordings.

        Args:
            cls (type): Dataset class.
            root (Path): Dataset root directory.
            geo (str): Geography code.
            clip_format (str, optional): Output audio format. Default: wav.
            max_samples_per_class (int | None, optional): Per-class clip cap. Default: None.
        """
        from tqdm import tqdm

        raw_path = cls.raw_metadata_path(root, geo)
        if not raw_path.exists():
            raise FileNotFoundError(f"{raw_path} not found. Run prepare(root, '{geo.lower()}_train_raw') first.")

        audio_dir = cls.audio_dir(root, geo)
        out_dir = cls.clips_dir(root, geo)
        out_dir.mkdir(parents=True, exist_ok=True)

        raw_df = pd.read_parquet(raw_path)
        rows: list[dict] = []
        class_counts: dict[str, int] = {}  # ebird_code → number of clips saved
        selected_intervals: dict[str, list[tuple[float, float]]] = {}

        for row in tqdm(raw_df.to_dict("records"), total=len(raw_df), desc=f"Extracting {geo} clips"):
            audio_path = audio_dir / Path(row["filepath"]).name
            if not audio_path.exists():
                logger.warning(f"Missing: {audio_path.name}")
                continue

            events = _as_list(row.get("detected_events"))
            clusters = _as_list(row.get("event_cluster"))
            # ebird_code_multilabel only ever carries the primary code in the raw training
            # metadata; genuine co-occurring species live in the separate ebird_code_secondary
            # column and must be merged in explicitly, or they are silently dropped from the
            # extracted clip's label.
            ebird_codes = _as_list(row.get("ebird_code_multilabel"))
            for code in _as_list(row.get("ebird_code_secondary")):
                if code not in ebird_codes:
                    ebird_codes.append(code)

            if len(events) == 0:
                continue

            # Skip recording entirely if all its classes are already at cap
            if max_samples_per_class is not None and len(ebird_codes) > 0:
                if all(class_counts.get(c, 0) >= max_samples_per_class for c in ebird_codes):
                    continue

            try:
                waveform, sr = torchaudio.load(audio_path)
            except Exception as e:
                logger.warning(f"Cannot load {audio_path.name}: {e}")
                continue

            if sr != _SAMPLE_RATE:
                waveform = torchaudio.transforms.Resample(sr, _SAMPLE_RATE)(waveform)

            duration = waveform.shape[1] / _SAMPLE_RATE
            stem = Path(row["filepath"]).stem
            source_file = Path(row["filepath"]).name
            source_intervals = selected_intervals.setdefault(source_file, [])
            clip_idx = 0

            for event, cluster in zip(events, clusters):
                if cluster == -1:
                    continue
                # Per-event cap check (long events produce multiple windows)
                if max_samples_per_class is not None and len(ebird_codes) > 0:
                    if all(class_counts.get(c, 0) >= max_samples_per_class for c in ebird_codes):
                        continue
                t_start, t_end = float(event[0]), float(event[1])
                windows = (
                    [_random_window(t_start, t_end, duration)]
                    if t_end - t_start <= _CLIP_DURATION
                    else _slide_windows(t_start, t_end, duration)
                )
                for ws, _ in windows:
                    interval = (ws, ws + _CLIP_DURATION)
                    if _overlaps(interval, source_intervals):
                        continue
                    clip = _extract_segment(waveform, ws)
                    clip_name = f"{stem}_ev{clip_idx}.{clip_format}"
                    _save_clip(out_dir / clip_name, clip, _SAMPLE_RATE, clip_format)
                    source_intervals.append(interval)
                    rows.append(
                        {
                            "filepath": clip_name,
                            "ebird_codes": ebird_codes,
                            "source_file": source_file,
                            "event_cluster": int(cluster),
                            "t_start": ws,
                            "t_end": ws + _CLIP_DURATION,
                        }
                    )
                    clip_idx += 1
                    if max_samples_per_class is not None:
                        for c in ebird_codes:
                            class_counts[c] = class_counts.get(c, 0) + 1

        pd.DataFrame(rows).to_parquet(cls.clips_index_path(root, geo), index=False)
        meta = {"max_samples_per_class": max_samples_per_class, "clip_format": clip_format, "n_clips": len(rows)}
        cls.clips_meta_path(root, geo).write_text(json.dumps(meta, indent=2))
        logger.info(f"Extracted {len(rows)} clips → {out_dir}")
        if max_samples_per_class is not None:
            logger.info(
                f"Per-class counts: min={min(class_counts.values(), default=0)}, "
                f"max={max(class_counts.values(), default=0)}, "
                f"classes={len(class_counts)}"
            )

    @classmethod
    def _resolve_subsets(cls, subset: str | list[str]) -> list[_SubsetSpec]:
        """Resolves configured subset names to their split specifications.

        Args:
            cls (type): Dataset class.
            subset (str | list[str]): BirdSet subset names.

        Returns:
            Resolved subset specifications.
        """
        names = [subset] if isinstance(subset, str) else list(subset)
        unknown = [s for s in names if s not in cls.SUBSETS]
        if unknown:
            raise ValueError(f"Unknown subset(s): {unknown}. Available: {list(cls.SUBSETS)}")
        return [cls.SUBSETS[s] for s in names]

    # --- init ---

    def __init__(
        self,
        root: Path | str,
        subset: str | list[str] = "sne_train",
        *,
        n_fft: int,
        hop_time: float,
        win_length: int | None = None,
        center: bool = True,
        width: int | None = None,
        transform: torch.nn.Module | None = None,
        max_samples_per_class: int | None = None,
    ):
        """Initializes a BirdSet spectrogram dataset.

        Args:
            root (Path | str): Dataset root directory.
            subset (str | list[str], optional): BirdSet subset names. Default: sne_train.
            n_fft (int): FFT size.
            hop_time (float): STFT hop duration in seconds.
            win_length (int | None, optional): STFT window length. Default: None.
            center (bool, optional): Whether STFT frames are centered. Default: True.
            width (int | None, optional): Expected STFT width. Default: None.
            transform (Module | None, optional): Sample transform. Default: None.
            max_samples_per_class (int | None, optional): Expected extraction cap. Default: None.
        """
        self.root = Path(root)
        self.subset = subset

        specs = self._resolve_subsets(subset)
        splits = {s.split for s in specs}
        if len(splits) > 1:
            raise ValueError(f"Cannot mix splits in a dataset: {splits}")
        split = splits.pop()
        self._is_raw = split == "train_raw"

        super().__init__(
            sample_rate=_SAMPLE_RATE,
            n_fft=n_fft,
            hop_time=hop_time,
            total_length=None if self._is_raw else int(_CLIP_DURATION * _SAMPLE_RATE),
            win_length=win_length,
            center=center,
            window="hann_window",
            padding=True,
            width=width,
            transform=transform,
        )

        frames, self._audio_dirs = [], {}
        for spec in specs:
            df, adir = self._load_geo_metadata(spec.geo, split)
            if spec.light_size is not None:
                n = min(spec.light_size, len(df))
                df = df.sample(n=n, random_state=42)
            if len(specs) > 1:
                df = df.assign(_geo=spec.geo)
            frames.append(df)
            self._audio_dirs[spec.geo] = adir

        self.metadata = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        self._single_geo = specs[0].geo if len(specs) == 1 else None

        logger.info(f"Loaded {subset}: {len(self.metadata)} samples")
        self._labels_cache = self._build_labels_cache()
        if max_samples_per_class is not None and split == "train":
            for spec in specs:
                self._validate_clips_cap(spec.geo, max_samples_per_class)

    def _load_geo_metadata(self, geo: str, split: str) -> tuple[pd.DataFrame, Path]:
        """Loads metadata and the audio directory for one geography and split.

        Args:
            geo (str): Geography code.
            split (str): Dataset split.

        Returns:
            Normalized metadata and audio directory.
        """
        if split == "train":
            path = self.clips_index_path(self.root, geo)
            if not path.exists():
                raise FileNotFoundError(f"{path} not found. Run prepare(root, '{geo.lower()}_train').")
            return cast(pd.DataFrame, pd.read_parquet(path)), self.clips_dir(self.root, geo)

        if split == "train_raw":
            path = self.raw_metadata_path(self.root, geo)
            if not path.exists():
                raise FileNotFoundError(f"{path} not found. Run prepare(root, '{geo.lower()}_train_raw').")
            df = pd.read_parquet(path)
            if "ebird_code_multilabel" in df.columns:
                df = df.rename(columns={"ebird_code_multilabel": "ebird_codes"})
            df = df.groupby("filepath", as_index=False)["ebird_codes"].first()
            return df.to_frame() if isinstance(df, pd.Series) else df, self.audio_dir(self.root, geo)

        path = self.test_metadata_path(self.root, geo)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run prepare(root, '{geo.lower()}_test').")
        df = pd.read_parquet(path)
        if "ebird_code_multilabel" in df.columns:
            df = df.rename(columns={"ebird_code_multilabel": "ebird_codes"})
        audio_dir = self.audio_dir(self.root, geo)
        if "filepath" not in df.columns:
            # Soundscape test clips are named ``{geo}_...``; training recordings
            # use Xeno-Canto identifiers and can share this directory.
            audio_files = sorted(
                file.name
                for file in audio_dir.iterdir()
                if file.is_file() and file.suffix.lower() == ".ogg" and file.name.startswith(f"{geo}_")
            )
            if len(audio_files) != len(df):
                raise RuntimeError(
                    f"Test metadata for {geo} contains {len(df)} rows, but {audio_dir} contains "
                    f"{len(audio_files)} OGG files. Re-run prepare(root, '{geo.lower()}_test')."
                )
            df = df.assign(filepath=audio_files)
        return df, audio_dir

    def _build_labels_cache(self) -> list[list[int]]:
        """Builds XCL class-index lists for every metadata row.

        Returns:
            Positive class indices for every sample.
        """
        labels = []
        for row in self.metadata.to_dict("records"):
            codes = _as_list(row["ebird_codes"])
            unknown = [c for c in codes if c not in EBIRD_CODE_TO_IDX]
            if unknown:
                logger.warning(f"Unknown ebird codes: {unknown}")
            labels.append([EBIRD_CODE_TO_IDX[c] for c in codes if c in EBIRD_CODE_TO_IDX])
        return labels

    def _validate_clips_cap(self, geo: str, expected: int) -> None:
        """Validates that extracted clips use the configured class cap.

        Args:
            geo (str): Geography code.
            expected (int): Required per-class clip cap.
        """
        meta_path = self.clips_meta_path(self.root, geo)
        if not meta_path.exists():
            raise RuntimeError(
                f"No extraction metadata found for {geo} at {meta_path}. "
                f"Re-run prepare() with max_samples_per_class={expected}."
            )
        meta = json.loads(meta_path.read_text())
        actual = meta.get("max_samples_per_class")
        if actual != expected:
            raise RuntimeError(
                f"Stale clips for {geo}: extracted with max_samples_per_class={actual}, "
                f"but config expects {expected}. Re-run prepare() with -m {expected}."
            )

    def __len__(self) -> int:
        """Returns the number of loaded samples.

        Returns:
            Number of samples.
        """
        return len(self.metadata)

    def get_class(self, idx: int) -> Tensor:
        """Returns the multi-hot XCL target for one sample.

        Args:
            idx (int): Sample index.

        Returns:
            Multi-hot target vector.
        """
        one_hot = torch.zeros(len(BIRD_NAMES_XENOCANTO), dtype=torch.float32)
        for i in self._labels_cache[idx]:
            one_hot[i] = 1.0
        return one_hot

    def get_identifier(self, idx: int) -> str:
        """Returns the clip filename stem for one sample.

        Args:
            idx (int): Sample index.

        Returns:
            Clip identifier.
        """
        return Path(self.metadata.iloc[idx]["filepath"]).stem

    def get_samples_metadata(self) -> list[SampleMetadata]:
        """Returns source paths and multi-label targets for all samples.

        Returns:
            Per-sample display metadata.
        """
        result = []
        for idx, row in enumerate(self.metadata.to_dict("records")):
            geo = row.get("_geo") or self._single_geo
            if geo is None:
                raise RuntimeError("BirdSet sample metadata is missing its geographical subset.")
            result.append(
                SampleMetadata(
                    target_indices=tuple(self._labels_cache[idx]),
                    source_path=self._audio_dirs[geo] / Path(row["filepath"]).name,
                )
            )
        return result

    def get_audio(self, idx: int) -> Tensor:
        """Loads one waveform and resamples it to the dataset sample rate.

        Args:
            idx (int): Sample index.

        Returns:
            Mono or multi-channel waveform.
        """
        row = self.metadata.iloc[idx].to_dict()
        geo = row.get("_geo") or self._single_geo
        audio_dir = self._audio_dirs[geo]
        filepath = Path(row["filepath"])
        audio_path = audio_dir / filepath.name

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        # Warn if the same clip exists in multiple formats
        other_fmts = [f for f in ("wav", "flac", "ogg") if f != filepath.suffix.lstrip(".")]
        duplicates = [f for f in other_fmts if (audio_dir / filepath.with_suffix(f".{f}").name).exists()]
        if duplicates:
            logger.warning(
                f"Clip {filepath.stem} exists as {filepath.suffix} and {duplicates}; loading {filepath.suffix}"
            )

        waveform, sr = torchaudio.load(audio_path)
        if sr != _SAMPLE_RATE:
            waveform = torchaudio.transforms.Resample(sr, _SAMPLE_RATE)(waveform)
        return waveform

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """Returns the transformed complex STFT and target for one sample.

        Args:
            idx (int): Sample index.

        Returns:
            Transformed spectrogram and multi-hot target.
        """
        audio = self.get_audio(idx)
        label = self.get_class(idx)

        spec = self.spectro_config.stft(audio.mean(dim=0))

        if self.expected_width is not None and not self._is_raw:
            spec = self._apply_expected_width(spec)

        # Structure-agnostic like torchvision's ImageFolder: the transform fully
        # owns the sample's shape (a leading Unsqueeze adds the batch dim) and
        # structure (the train splitter returns a (clean, noisy, mask) tuple).
        return self.transform(spec), label

    @property
    def classes(self) -> list[str]:
        """Returns the XCL eBird-code vocabulary.

        Returns:
            Ordered XCL eBird codes.
        """
        return BIRD_NAMES_XENOCANTO

    @property
    def num_classes(self) -> int:
        """Returns the XCL output dimension.

        Returns:
            Number of XCL classes.
        """
        return len(BIRD_NAMES_XENOCANTO)

    @property
    def root_path(self) -> Path:
        """Returns the dataset root directory.

        Returns:
            Dataset root directory.
        """
        return self.root
