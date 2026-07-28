from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from loguru import logger
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data.dataset import Dataset
from tqdm import trange


@dataclass
class SpectroConfig:
    """FFT parameters for STFT computation. Serializable to/from YAML."""

    sample_rate: int
    # FFT size.
    n_fft: int
    # Hop length in seconds.
    hop_time: float
    # The length of the audio signal. If the signal is shorter, it will be padded with zeros.
    total_length: int | None
    # Optional window length. If None, defaults to n_fft.
    win_length: int | None = None
    # Whether to pad input so t-th frame is centered at time t * hop_length.
    center: bool = True
    # The name of the window function to apply in torch.
    window: str = "hann_window"
    # If True, allows computed width <= target width and right-pads missing frames.
    padding: bool = False

    @property
    def audio_time(self) -> float | None:
        """Returns the configured audio duration.

        Returns:
            Duration in seconds, if fixed.
        """
        if self.total_length is None:
            return None
        return self.total_length / self.sample_rate

    @property
    def hop_length(self) -> int:
        """Returns the STFT hop length in samples.

        Returns:
            Hop length in samples.
        """
        return int(self.hop_time * self.sample_rate)

    @property
    def width(self) -> int | None:
        """Returns the expected STFT frame count.

        Returns:
            Number of STFT frames, if audio length is fixed.
        """
        if self.total_length is None:
            return None

        if self.center:
            return int(self.total_length / self.hop_length) + 1

        # center=False follows standard STFT framing without symmetric padding.
        if self.total_length < self.n_fft:
            return 0
        return int((self.total_length - self.n_fft) / self.hop_length) + 1

    def stft(self, input_audio: Tensor) -> Tensor:
        """Computes a complex STFT with this configuration.

        Args:
            input_audio (Tensor): Waveform to transform.

        Returns:
            Complex STFT tensor.
        """
        window_fn = getattr(torch, self.window, None)
        if not callable(window_fn):
            raise ValueError(f"Unknown STFT window function: {self.window}")
        window_fn = cast(Callable[[int], Tensor], window_fn)

        win_length = self.win_length or self.n_fft

        return torch.stft(
            input_audio,
            n_fft=self.n_fft,
            win_length=win_length,
            hop_length=self.hop_length,
            normalized=False,
            window=window_fn(win_length),
            center=self.center,
            return_complex=True,
        )


class LabeledSpectroDataset(ABC, Dataset[tuple[Tensor, int]]):
    """Base class for labeled datasets represented by complex spectrograms.

    Attributes:
        spectro_config: STFT configuration used to create samples.
        transform: Transform applied to each complex STFT.
        expected_width: Requested STFT width after padding.
    """

    spectro_config: SpectroConfig
    transform: torch.nn.Module
    expected_width: int | None

    def __init__(
        self,
        *,
        sample_rate: int,
        n_fft: int,
        hop_time: float,
        total_length: int | None,
        width: int | None,
        window: "str" = "hann_window",
        win_length: int | None = None,
        center: bool = True,
        padding: bool = False,
        transform: torch.nn.Module | None = None,
    ) -> None:
        """Initializes shared spectrogram dataset configuration.

        Args:
            sample_rate (int): Audio sample rate.
            n_fft (int): FFT size.
            hop_time (float): Hop duration in seconds.
            total_length (int | None): Fixed waveform length.
            width (int | None): Expected STFT width.
            window (str, optional): Torch window function. Default: hann_window.
            win_length (int | None, optional): STFT window length. Default: None.
            center (bool, optional): Whether STFT frames are centered. Default: True.
            padding (bool, optional): Whether shorter STFTs may be padded. Default: False.
            transform (Module | None, optional): Sample transform. Default: None.
        """
        self.transform = transform if transform is not None else torch.nn.Identity()
        self.spectro_config = SpectroConfig(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_time=hop_time,
            total_length=total_length,
            win_length=win_length,
            center=center,
            window=window,
            padding=padding,
        )
        self.expected_width = width
        computed_width = self.spectro_config.width
        if width is None or computed_width is None:
            return
        if padding:
            assert computed_width <= width, f"Width mismatch: {computed_width} > {width}"
        else:
            assert computed_width == width, f"Width mismatch: {computed_width} != {width}"

    @abstractmethod
    def __len__(self) -> int:
        """Returns the number of dataset samples.

        Returns:
            Number of samples.
        """
        ...

    @property
    @abstractmethod
    def root_path(self) -> Path:
        """Returns the directory storing audio and spectrograms.

        Returns:
            Dataset root directory.
        """

    @abstractmethod
    def get_class(self, idx: int) -> Tensor:
        """Returns the target for one sample.

        Args:
            idx (int): Sample index.

        Returns:
            Target tensor.
        """
        ...

    @property
    @abstractmethod
    def classes(self) -> list[str]:
        """Returns ordered class names.

        Returns:
            Class names.
        """
        ...

    @property
    @abstractmethod
    def num_classes(self) -> int:
        """Returns the number of output classes.

        Returns:
            Number of classes.
        """
        ...

    @abstractmethod
    def get_audio(self, idx: int) -> Tensor:
        """Loads one waveform.

        Args:
            idx (int): Sample index.

        Returns:
            Waveform shaped ``(channels, samples)``.
        """

    @abstractmethod
    def get_identifier(self, idx: int) -> str:
        """Returns a stable identifier for one sample.

        Args:
            idx (int): Sample index.

        Returns:
            Unique sample identifier.
        """

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """Load a cached STFT and apply the configured sample transform.

        Args:
            idx (int): Sample index.

        Returns:
            The transformed complex spectrogram and its target tensor.
        """
        path = self.spectro_path
        if not path.exists():
            raise ValueError("The spectrograms have not been generated. Call `generate_spectrograms` before using")
        file_id = self.get_identifier(idx)
        data = np.load(path / f"{file_id}.npy").astype(np.float32)
        spec = torch.view_as_complex(torch.from_numpy(data))
        spec = self._apply_expected_width(spec)
        return self.transform(spec.unsqueeze(0)).squeeze(0), self.get_class(idx)

    @property
    def spectro_path(self) -> Path:
        """Returns the directory containing cached STFTs.

        Returns:
            Cache directory.
        """
        n_fft = self.spectro_config.n_fft
        hop_length = self.spectro_config.hop_length
        return self.root_path / f"spectro_{n_fft}_{hop_length}"

    def _apply_expected_width(self, spec: Tensor) -> Tensor:
        """Pads a spectrogram to its configured width when allowed.

        Args:
            spec (Tensor): Complex STFT tensor.

        Returns:
            STFT with the expected width.
        """
        expected_width = getattr(self, "expected_width", None)
        if expected_width is None:
            return spec

        current_width = spec.shape[-1]
        if current_width == expected_width:
            return spec

        if current_width > expected_width:
            raise ValueError(f"Width mismatch: {current_width} > expected {expected_width}")

        if not self.spectro_config.padding:
            raise ValueError(f"Width mismatch: {current_width} != expected {expected_width}")

        return F.pad(spec, (0, expected_width - current_width))

    def generate_spectrograms(self, force_generate: bool) -> None:
        """Generates and caches STFTs for every dataset sample.

        Args:
            force_generate (bool): Whether existing cache entries may be overwritten.
        """
        self.spectro_path.mkdir(parents=True, exist_ok=True)

        for i in trange(
            len(self),
            desc=f"Creating STFTs in {self.spectro_path}",
        ):
            sound = self.get_audio(i)
            sample_length = sound.shape[1]
            config = self.spectro_config
            if config.total_length is None:
                raise ValueError("Cannot cache spectrograms without SpectroConfig.total_length.")
            if sample_length != config.total_length:
                raise ValueError(
                    f"sound {i} of has incorrect length: expected {config.total_length} from config, but sample has length {sample_length}"
                )
            spec = config.stft(sound)[0]
            spec = self._apply_expected_width(spec)
            spec_stored = torch.stack([spec.real, spec.imag], dim=-1).half()
            file_id = self.get_identifier(i)
            save_path = self.spectro_path / f"{file_id}.npy"
            if save_path.exists() and not force_generate:
                logger.info(f"spectrogram {save_path} already generated, skipping dataset. Use `force` to override")
                return
            np.save(save_path, spec_stored.cpu().numpy())
