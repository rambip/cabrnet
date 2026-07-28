from typing import Any, Literal

import torch
import torchaudio.functional as F
from einops import rearrange, repeat
from loguru import logger
from torch import Tensor, nn

from cabrnet.core.utils.data import DatasetManager


def get_spectrogram_depiction_transforms(
    dataset_config: dict[str, Any],
) -> tuple[nn.Module, "SpectrogramImage"]:
    """Builds the model-input and display stages used by audio depictors.

    Args:
        dataset_config (dict[str, Any]): Dataset configuration containing projection transforms.

    Returns:
        Model-input transform and spectrogram display transform.
    """
    spectro_to_img = DatasetManager.get_dataset_transform_stage(dataset_config, "projection_set", "spectrogram_image")
    if not isinstance(spectro_to_img, SpectrogramImage):
        raise TypeError(f"spectrogram_image must be SpectrogramImage, got {type(spectro_to_img)!r}.")
    feature_transform = DatasetManager.get_dataset_transform_stages(
        dataset_config,
        "projection_set",
        first_stage="spectrogram_image",
        last_stage="normalize",
    )
    if not isinstance(feature_transform, nn.Module):
        raise TypeError(f"Expected audio feature transforms to form a torch module, got {type(feature_transform)!r}.")
    return feature_transform, spectro_to_img


class Unsqueeze(nn.Module):
    """Add a leading dimension so batch-first transforms run on a single sample.

    birdset hands the transform pipeline a bare ``(F, T)`` spectrogram (like
    ImageFolder hands a single image). Placing this first lets every downstream
    transform keep its batch-first ``(B, ...)`` convention with ``B = 1``.

    The single-view (test) pipeline pairs this with a trailing ``Squeeze`` so the
    default collate stacks normally; the paired (train) pipeline lets the
    splitter consume the leading dim instead.
    """

    def __init__(self, dim: int = 0):
        """Initializes the inserted dimension.

        Args:
            dim (int, optional): Dimension to insert. Default: 0.
        """
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        """Adds the configured dimension.

        Args:
            x (Tensor): Input tensor.

        Returns:
            Tensor with one extra dimension.
        """
        return x.unsqueeze(self.dim)


class Squeeze(nn.Module):
    """Strip the leading batch-of-one dimension added by ``Unsqueeze``.

    Mirrors ``Unsqueeze`` at the end of the single-view pipeline so each sample
    is ``(C, F, T)`` again and the default DataLoader collate stacks it to a
    real batch ``(B, C, F, T)`` — no custom collate needed.
    """

    def __init__(self, dim: int = 0):
        """Initializes the removed dimension.

        Args:
            dim (int, optional): Dimension to remove. Default: 0.
        """
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        """Removes the configured singleton dimension.

        Args:
            x (Tensor): Input tensor.

        Returns:
            Tensor with the singleton dimension removed.
        """
        return x.squeeze(self.dim)


def _create_triangular_filterbank(
    all_freqs: Tensor,
    f_pts: Tensor,
) -> Tensor:
    """Create a triangular filter bank.

    Args:
        all_freqs (Tensor): STFT frequency points.
        f_pts (Tensor): Filter mid points.

    Returns:
        Triangular filterbank, shape (n_freqs, n_bands).

    """
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = rearrange(f_pts, "p -> 1 p") - rearrange(all_freqs, "f -> f 1")
    zero = torch.zeros(1)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return torch.max(zero, torch.min(down_slopes, up_slopes))


def logscale_fbanks(
    n_freqs: int,
    f_min: float,
    f_max: float,
    n_bands: int,
    sample_rate: int,
) -> Tensor:
    r"""Create a frequency bin conversion matrix with logarithmic spacing.

    Args:
        n_freqs (int): Number of STFT frequency bins.
        f_min (float): Minimum frequency in Hz.
        f_max (float): Maximum frequency in Hz.
        n_bands (int): Number of log filterbanks.
        sample_rate (int): Audio sample rate in Hz.

    Returns:
        Triangular filterbank matrix, shape (n_freqs, n_bands).

    """
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    f_pts = torch.logspace(torch.log10(torch.tensor(f_min)), torch.log10(torch.tensor(f_max)), n_bands + 2)
    fb = _create_triangular_filterbank(all_freqs, f_pts)

    zero_bands = (fb.max(dim=0).values == 0.0).nonzero(as_tuple=True)[0].tolist()
    if zero_bands:
        logger.warning(
            f"Filterbank bands {zero_bands} have all zero values. \n"
            "This means those frequency filters contain no STFT bin. \n"
            f"To fix: increase `n_freqs`, decrease `n_bands`, or raise `f_min` (currently {f_min} Hz)\n"
            f"so the lowest filter spans at least one bin (bin resolution is {(sample_rate / 2) / (n_freqs - 1):.2f} Hz). \n"
            f"Also verify `f_max` ({f_max} Hz) does not exceed Nyquist ({sample_rate / 2} Hz)."
        )

    return fb


class SpectrogramImage(nn.Module):
    """Module that converts spectrograms to spectrogram images.

    Processing order:
        1. Get magnitude: |spec| ^ power
        2. Apply frequency scale: @ filterbank (mel or log)
        3. Apply magnitude scale: power / db / log
        4. Apply final_scaling.

    Args:
        n_fft: FFT size (determines number of frequency bins)
        n_bands: Number of frequency bands (mel or log depending on frequency_scale)
        sample_rate: Sample rate of the audio
        f_min: Minimum frequency (Hz)
        f_max: Maximum frequency (Hz)
        power: Exponent for magnitude (|spec| ^ power)
        frequency_scale: Frequency scaling method ("mel" or "log")
        mel_scale: Mel scale to use ("htk" or "slaney")
        magnitude_scale: How to scale magnitude after frequency transform ("power", "db", or "log")
        alpha: Exponent for power magnitude scaling (used when magnitude_scale="power")
        amin: Minimum amplitude for clamping before magnitude scale
        final_scaling: Final scaling factor applied to result
        top_db: Reference db for amplitude_to_DB when magnitude_scale="db".

    """

    def __init__(
        self,
        n_fft: int = 1024,
        n_bands: int = 128,
        sample_rate: int = 16000,
        f_min: float = 0.0,
        f_max: float | None = None,
        power: float = 2.0,
        frequency_scale: Literal["log", "mel"] = "mel",
        mel_scale: str = "htk",
        mel_norm: str | None = None,
        magnitude_scale: Literal["db", "power", "log"] = "db",
        alpha: float | None = None,
        amin: float = 1e-10,
        final_scaling: float = 1.0,
        top_db: float = 80.0,
    ):
        """Initializes the spectrogram-to-image transform.

        Args:
            n_fft (int, optional): FFT size. Default: 1024.
            n_bands (int, optional): Output frequency bands. Default: 128.
            sample_rate (int, optional): Audio sample rate. Default: 16000.
            f_min (float, optional): Minimum frequency. Default: 0.0.
            f_max (float | None, optional): Maximum frequency. Default: None.
            power (float, optional): Magnitude exponent. Default: 2.0.
            frequency_scale (str, optional): Frequency conversion scale. Default: mel.
            mel_scale (str, optional): Mel conversion convention. Default: htk.
            mel_norm (str | None, optional): Mel filter normalization. Default: None.
            magnitude_scale (str, optional): Magnitude conversion scale. Default: db.
            alpha (float | None, optional): Power-scale exponent. Default: None.
            amin (float, optional): Minimum magnitude. Default: 1e-10.
            final_scaling (float, optional): Final output scaling. Default: 1.0.
            top_db (float, optional): Maximum dB range. Default: 80.0.
        """
        super().__init__()

        # Validate parameters
        if magnitude_scale not in ("power", "db", "log"):
            raise ValueError(f"magnitude_scale must be 'power', 'db' or 'log', got '{magnitude_scale}'")
        if frequency_scale not in ("mel", "log"):
            raise ValueError(f"frequency_scale must be 'mel' or 'log', got '{frequency_scale}'")
        if magnitude_scale == "power" and alpha is None:
            raise ValueError("magnitude_power must be specified when magnitude_scale='power'")
        if frequency_scale == "mel" and mel_scale not in ("htk", "slaney"):
            raise ValueError(f"mel_scale must be 'htk' or 'slaney', got '{mel_scale}'")
        if f_max is not None and f_max <= f_min:
            raise ValueError(f"f_max must be greater than f_min, got f_min={f_min}, f_max={f_max}")

        self.n_fft = n_fft
        self.n_bands = n_bands
        self.sample_rate = sample_rate
        self.f_min = f_min
        self.f_max = f_max or sample_rate / 2
        self.magnitude_scale: Literal["db", "power", "log"] = magnitude_scale
        self.frequency_scale: Literal["log", "mel"] = frequency_scale
        self.amin = amin
        self.mel_scale = mel_scale
        self.mel_norm = mel_norm
        self.alpha: float = 1.0 if alpha is None else alpha
        self.power = power
        self.final_scaling = final_scaling
        self.top_db = top_db

        # Precompute filterbank for the expected number of frequency bins
        n_freqs = n_fft // 2 + 1
        if self.frequency_scale == "mel":
            self.register_buffer(
                "filterbank",
                F.melscale_fbanks(
                    n_freqs=n_freqs,
                    f_min=self.f_min,
                    f_max=self.f_max,
                    n_mels=self.n_bands,
                    norm=self.mel_norm,
                    sample_rate=self.sample_rate,
                    mel_scale=self.mel_scale,
                ),
            )
        elif self.frequency_scale == "log":
            self.register_buffer(
                "filterbank",
                logscale_fbanks(
                    n_freqs=n_freqs,
                    n_bands=self.n_bands,
                    sample_rate=self.sample_rate,
                    f_min=self.f_min,
                    f_max=self.f_max,
                ),
            )

    def forward(self, spec: Tensor) -> Tensor:
        """Convert complex or real spectrogram to spectrogram image.

        Args:
            spec (Tensor): Complex or real spectrogram, shape (batch, n_freqs, n_time).

        Returns:
            Float spectrogram image, shape (batch, n_bands, n_time).

        """
        assert spec.dim() == 3, f"SpectrogramImage expects (batch, freq, time), got {tuple(spec.shape)}"

        # Step 1: Get magnitude
        spec = torch.abs(spec) ** self.power

        # Step 2: Apply frequency scale via einsum — avoids the double transpose
        spec_frequency_scaled = torch.einsum("b f t, f n -> b n t", spec, self.filterbank)
        spec_frequency_scaled = spec_frequency_scaled.clamp(min=self.amin)

        # Step 3: Apply magnitude scale
        if self.magnitude_scale == "power":
            result = spec_frequency_scaled**self.alpha
        elif self.magnitude_scale == "db":
            # amplitude_to_DB computes top_db per batch element only for 4D+ inputs.
            # Add a dummy channel dim so each spectrogram in the batch gets its own reference.
            result = rearrange(
                F.amplitude_to_DB(
                    rearrange(spec_frequency_scaled, "b n t -> b 1 n t"),
                    multiplier=10,
                    db_multiplier=0,
                    amin=0,
                    top_db=self.top_db,
                ),
                "b 1 n t -> b n t",
            )
        elif self.magnitude_scale == "log":
            result = torch.log(spec_frequency_scaled)

        return result.mul(self.final_scaling)


class UnsqueezeChannel(nn.Module):
    """Adds or repeats the channel dimension of a spectrogram image."""

    def __init__(self, size):
        """Initializes paired channel expansion.

        Args:
            size (int): Number of output channels.
        """
        """Initializes the output channel count.

        Args:
            size (int): Number of repeated output channels.
        """
        super().__init__()
        self.size = size

    def forward(self, input: Tensor) -> Tensor:
        """Repeats a spectrogram along a new channel dimension.

        Args:
            input (Tensor): Batch of spectrogram images.

        Returns:
            Channel-expanded spectrogram batch.
        """
        return repeat(input, "b f t -> b c f t", c=self.size)


class SpectrogramImagePair(nn.Module):
    """Apply ``SpectrogramImage`` to clean/modulated views and pass mask through."""

    def __init__(self, **kwargs):
        """Initializes the shared spectrogram image transform.

        Args:
            **kwargs: Parameters forwarded to ``SpectrogramImage``.
        """
        super().__init__()
        self.transform = SpectrogramImage(**kwargs)

    def forward(self, packed: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Expands both paired views while preserving their mask.

        Args:
            packed (tuple[Tensor, Tensor, Tensor]): Clean view, modulated view, and mask.

        Returns:
            Channel-expanded views and unchanged mask.
        """
        """Transforms paired spectrograms while preserving their mask.

        Args:
            packed (tuple[Tensor, Tensor, Tensor]): Clean view, modulated view, and mask.

        Returns:
            Transformed views and unchanged mask.
        """
        clean, modulated, mask = packed
        return self.transform(clean), self.transform(modulated), mask


class UnsqueezeChannelPair(nn.Module):
    """Apply ``UnsqueezeChannel`` to clean/modulated views and pass mask through."""

    def __init__(self, size):
        """Initializes paired channel expansion.

        Args:
            size (int): Number of output channels.
        """
        super().__init__()
        self.transform = UnsqueezeChannel(size=size)

    def forward(self, packed: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Expands both paired views while preserving their mask.

        Args:
            packed (tuple[Tensor, Tensor, Tensor]): Clean view, modulated view, and mask.

        Returns:
            Channel-expanded views and unchanged mask.
        """
        clean, modulated, mask = packed
        return self.transform(clean), self.transform(modulated), mask


class Normalize(nn.Module):
    """Affine normalization ``(x - mean) / std``.

    Replaces ``torchvision.Normalize`` with a scalar mean/std version. Because
    the mask is now carried explicitly (no longer recovered from exact zeros),
    normalization is free to use the true dataset mean.
    """

    def __init__(self, mean: float, std: float):
        """Initializes affine normalization.

        Args:
            mean (float): Dataset mean.
            std (float): Dataset standard deviation.
        """
        super().__init__()
        self.mean = mean
        self.std = std

    def forward(self, x: Tensor) -> Tensor:
        """Applies affine normalization.

        Args:
            x (Tensor): Input tensor.

        Returns:
            Normalized tensor.
        """
        return (x - self.mean) / self.std
