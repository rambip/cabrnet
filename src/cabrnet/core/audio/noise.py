import torch
from einops import rearrange
from torch import Tensor, nn
from torchaudio.transforms import FrequencyMasking, TimeMasking

__all__ = ["ColoredNoise", "ColoredNoiseAugmentor", "FrequencyMasking", "TimeMasking"]

_NOISE_COLORS = frozenset({"white", "pink", "brown"})


class ColoredNoiseBank(nn.Module):
    """Pre-computes a bank of colored noise STFTs.

    Noise colors and their power spectral densities:
        'white': flat (0 dB/octave)
        'pink':  1/f  (-10 dB/octave)
        'brown': 1/f² (-20 dB/octave)

    This uses a white noise in the frequency domain, and filter it to get the other colors.
    Note that `width` and `hop_length` must match the original signal, otherwise it creates phase artifacts.
    """

    def __init__(
        self,
        n_fft: int,
        width: int,
        hop_length: int,
        color: str = "brown",
        window: str = "hann_window",
        bank_size: int = 256,
    ) -> None:
        """Initializes colored-noise augmentation.

        Args:
            n_fft (int): FFT size.
            width (int): STFT frame count.
            hop_length (int): STFT hop length.
            color (str | list[str], optional): Available noise colors. Default: brown.
            window (str, optional): Torch window function. Default: hann_window.
            noise_ratio (float | None, optional): Peak noise ratio. Default: None.
            quantile (float | None, optional): Signal magnitude quantile. Default: None.
            probability (float, optional): Per-sample augmentation probability. Default: 1.0.
            bank_size (int, optional): Number of samples per color bank. Default: 256.
        """
        """Initializes a bank of colored-noise STFTs.

        Args:
            n_fft (int): FFT size.
            width (int): STFT frame count.
            hop_length (int): STFT hop length.
            color (str, optional): Noise color. Default: brown.
            window (str, optional): Torch window function. Default: hann_window.
            bank_size (int, optional): Number of noise samples. Default: 256.
        """
        if color not in _NOISE_COLORS:
            raise ValueError(f"color must be one of {sorted(_NOISE_COLORS)}, got '{color}'")
        super().__init__()
        self.n_fft = n_fft
        self.width = width
        self.color = color
        window_fn = getattr(torch, window, torch.hann_window)
        bank = self._build_bank(bank_size, hop_length, window_fn(n_fft))
        self.bank_size = bank_size
        self.register_buffer("bank", bank)  # [bank_size, freq_bins, time_frames]
        self.bank: Tensor

    def _colored_noise(self, length: int) -> torch.Tensor:
        """Generates one normalized colored-noise waveform.

        Args:
            length (int): Number of waveform samples.

        Returns:
            Colored noise waveform.
        """
        white = torch.randn(length)
        if self.color == "white":
            return white / white.std()
        fft = torch.fft.rfft(white)
        freqs = torch.fft.rfftfreq(length)
        freqs[0] = 1.0  # avoid DC division by zero
        exponent = {"pink": 0.5, "brown": 1.0}[self.color]
        n = torch.fft.irfft(fft / freqs.pow(exponent), n=length)
        return n / n.std()

    @torch.no_grad()
    def _build_bank(self, bank_size: int, hop_length: int, window: Tensor) -> Tensor:
        """Builds the reusable colored-noise STFT bank.

        Args:
            bank_size (int): Number of noise samples.
            hop_length (int): STFT hop length.
            window (Tensor): STFT window.

        Returns:
            Noise STFT bank.
        """
        samples = []
        total_length = (self.width - 1) * hop_length
        for _ in range(bank_size):
            stft = torch.stft(
                self._colored_noise(total_length),
                n_fft=self.n_fft,
                hop_length=hop_length,
                win_length=self.n_fft,
                window=window,
                return_complex=True,
                center=True,
            )
            samples.append(stft)
        return torch.stack(samples)  # [bank_size, F, T]

    def forward(self, coefficients: Tensor) -> Tensor:
        """Returns randomly selected noise STFTs scaled per input sample.

        Args:
            coefficients (Tensor): Per-sample noise scaling coefficients.

        Returns:
            Scaled noise STFTs.
        """
        assert coefficients.ndim == 1
        indices = torch.randint(low=0, high=self.bank_size, size=(coefficients.shape[0],), device=self.bank.device)
        noise = self.bank[indices]
        return torch.einsum("b f t, b -> b f t", noise, coefficients)


class ColoredNoise(nn.Module):
    """Adds colored noise to complex STFT tensors.

    Noise is scaled per sample to a reference signal amplitude.
    The reference amplitude is either a fraction of the signal's peak (``noise_ratio``
    ) or a quantile of the signal's magnitude distribution (``quantile``)

    Args:
        color: 'white' (flat), 'pink' (1/f), or 'brown' (1/f²) — or a list of
            these, in which case one color is drawn uniformly at random per
            sample.
        noise_ratio: Peak SNR target — max(|noise|) / max(|signal|).
            Mutually exclusive with ``quantile``.
        quantile: Quantile (0-1) of |signal| used as the noise's target peak
            amplitude instead of the signal's max. Mutually exclusive with
            ``noise_ratio``.
        probability: Per-sample probability of adding noise at all. Default: 1.0
            (always add noise).

    """

    def __init__(
        self,
        n_fft: int,
        width: int,
        hop_length: int,
        *,
        color: str | list[str] = "brown",
        window: str = "hann_window",
        noise_ratio: float | None = None,
        quantile: float | None = None,
        probability: float = 1.0,
        bank_size: int = 256,
    ) -> None:
        """Initializes colored-noise augmentation.

        Args:
            n_fft (int): FFT size.
            width (int): STFT frame count.
            hop_length (int): STFT hop length.
            color (str | list[str], optional): Available noise colors. Default: brown.
            window (str, optional): Torch window function. Default: hann_window.
            noise_ratio (float | None, optional): Peak noise ratio. Default: None.
            quantile (float | None, optional): Signal magnitude quantile. Default: None.
            probability (float, optional): Per-sample augmentation probability. Default: 1.0.
            bank_size (int, optional): Number of samples per color bank. Default: 256.
        """
        super().__init__()
        if (noise_ratio is None) == (quantile is None):
            raise ValueError("Specify exactly one of noise_ratio or quantile")
        self.noise_ratio = noise_ratio
        self.quantile = quantile
        self.probability = probability
        colors = [color] if isinstance(color, str) else list(color)
        self.noise_banks = nn.ModuleList(
            ColoredNoiseBank(
                n_fft=n_fft,
                width=width,
                hop_length=hop_length,
                color=c,
                window=window,
                bank_size=bank_size,
            )
            for c in colors
        )

    def _get_noise_bank(self, index: int) -> ColoredNoiseBank:
        """Returns one typed noise bank from the module list.

        Args:
            index (int): Bank index.

        Returns:
            Selected noise bank.
        """
        bank = self.noise_banks[index]
        if not isinstance(bank, ColoredNoiseBank):
            raise TypeError(f"Expected ColoredNoiseBank, got {type(bank)!r}.")
        return bank

    def _draw_noise(self, b: int, device: torch.device) -> Tensor:
        """Draws raw noise from one random color bank per sample.

        Args:
            b (int): Batch size.
            device (torch.device): Destination device.

        Returns:
            Unscaled noise STFTs.
        """
        if len(self.noise_banks) == 1:
            return self._get_noise_bank(0)(torch.ones(b, device=device))
        color_idx = torch.randint(low=0, high=len(self.noise_banks), size=(b,), device=device)
        first_bank = self._get_noise_bank(0)
        f, t = first_bank.bank.shape[1:]
        noise = torch.empty(b, f, t, dtype=first_bank.bank.dtype, device=device)
        for ci in range(len(self.noise_banks)):
            select = color_idx == ci
            if select.any():
                noise[select] = self._get_noise_bank(ci)(torch.ones(int(select.sum().item()), device=device))
        return noise

    def sample_noise(self, stft: Tensor) -> Tensor:
        """Draws colored noise scaled to each sample's reference amplitude.

        Args:
            stft (Tensor): Complex STFT batch.

        Returns:
            Scaled noise STFTs.
        """
        b = stft.shape[0]
        noise = self._draw_noise(b, stft.device)
        noise_max = noise.abs().amax(dim=(-2, -1))  # [B]
        if self.quantile is not None:
            sig_ref = torch.quantile(stft.abs().reshape(b, -1), self.quantile, dim=-1)  # [B]
        else:
            if self.noise_ratio is None:
                raise RuntimeError("ColoredNoise must define noise_ratio or quantile.")
            sig_ref = stft.abs().amax(dim=(-2, -1)) * self.noise_ratio  # [B]
        scale = sig_ref / noise_max
        if self.probability < 1.0:
            scale = scale * (torch.rand(b, device=stft.device) < self.probability)
        return torch.einsum("b f t, b -> b f t", noise, scale)

    def forward(self, stft: Tensor) -> Tensor:
        """Adds sampled colored noise to a complex STFT batch.

        Args:
            stft (Tensor): Complex STFT batch.

        Returns:
            Augmented STFT batch.
        """
        if not torch.is_complex(stft):
            raise ValueError("Input must be a complex STFT tensor.")
        return stft + self.sample_noise(stft)


class ColoredNoiseAugmentor(nn.Module):
    r"""Generates multiple colored-noise STFT augmentations for attribution."""

    def __init__(
        self,
        n_fft: int,
        width: int,
        hop_length: int,
        color: str = "brown",
        num_samples: int = 16,
        noise_ratio: float = 0.1,
        bank_size: int = 256,
        include_identity: bool = False,
    ) -> None:
        """Initializes the attribution noise augmentor.

        Args:
            n_fft (int): FFT size.
            width (int): STFT frame count.
            hop_length (int): STFT hop length.
            color (str, optional): Noise color. Default: brown.
            num_samples (int, optional): Number of augmented views. Default: 16.
            noise_ratio (float, optional): Peak noise ratio. Default: 0.1.
            bank_size (int, optional): Number of noise-bank samples. Default: 256.
            include_identity (bool, optional): Whether to retain the original view. Default: False.
        """
        super().__init__()
        self.num_samples = num_samples
        self.include_identity = include_identity
        self.colored_noise = ColoredNoise(
            n_fft=n_fft,
            width=width,
            hop_length=hop_length,
            color=color,
            noise_ratio=noise_ratio,
            bank_size=bank_size,
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        """Generates attribution views from one complex STFT.

        Args:
            input_tensor (Tensor): Single-item complex STFT batch.

        Returns:
            Stacked augmented STFT views.
        """
        if self.include_identity:
            if self.num_samples < 1:
                raise ValueError("ColoredNoiseAugmentor: num_samples must be >= 1 when include_identity=True")
            augmented = [rearrange(input_tensor, "1 f t -> f t")]
            augmented.extend(
                rearrange(self.colored_noise(input_tensor), "1 f t -> f t") for _ in range(self.num_samples - 1)
            )
        else:
            augmented = [rearrange(self.colored_noise(input_tensor), "1 f t -> f t") for _ in range(self.num_samples)]
        return torch.stack(augmented)
