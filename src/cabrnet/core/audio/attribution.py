"""Helpers to compute attribution on spectrograms."""

from __future__ import annotations

import numpy as np
import torch
import torchaudio
from torch import Tensor
from torchvision.transforms import GaussianBlur

from cabrnet.core.audio.datasets import SpectroConfig


def attribution_to_audio(
    attribution: np.ndarray | Tensor,
    complex_stft: Tensor,
    spectro_config: SpectroConfig,
    quantile: float = 0.98,
    blur_kernel: int = 3,
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """Generate audio by retaining the most attributed complex-STFT regions.

    Args:
        attribution (ndarray | Tensor): Attribution scores in mel-frequency space.
        complex_stft (Tensor): Original complex STFT providing phase information.
        spectro_config (SpectroConfig): STFT configuration used to reconstruct audio.
        quantile (float, optional): Attribution quantile retained in the output. Default: 0.98.
        blur_kernel (int, optional): Kernel size used to smooth attribution scores. Default: 3.
        blur_sigma (float, optional): Gaussian blur standard deviation. Default: 1.0.

    Returns:
        Reconstructed waveform samples.
    """
    attr = torch.as_tensor(np.asarray(attribution), dtype=torch.float32)
    if attr.ndim == 2:
        attr = attr.unsqueeze(0)  # (1, n_mels, T)

    blur = GaussianBlur(kernel_size=blur_kernel, sigma=blur_sigma)
    smooth = blur(attr)
    # `>=` (not `>`) so a uniform attribution keeps everything instead of nothing;
    # for a continuous attribution at a high quantile the two are equivalent.
    mask = smooth >= torch.quantile(smooth, quantile)  # (C, n_mels, T) bool

    n_mels = attr.shape[1]
    complex_stft = torch.as_tensor(complex_stft)
    n_stft = complex_stft.shape[-2]  # linear frequency bins (n_fft // 2 + 1)

    inv_mel = torchaudio.transforms.InverseMelScale(
        n_stft=n_stft,
        n_mels=n_mels,
        sample_rate=spectro_config.sample_rate,
        driver="gelsd",  # rank-tolerant lstsq: the binary mask is rank-deficient
    )

    # Map each channel's mel mask onto the linear grid, then average to (n_stft, T).
    linear_masks = []
    for ch in range(mask.shape[0]):
        mel_mask_ch = mask[ch].unsqueeze(0).float()  # (1, n_mels, T)
        linear_masks.append(inv_mel(mel_mask_ch).squeeze(0).gt(0).float())  # (n_stft, T)
    linear_mask = torch.stack(linear_masks, dim=0).mean(dim=0)  # (n_stft, T)

    masked = complex_stft * linear_mask  # broadcast over the complex STFT
    return _istft(masked, spectro_config)


def _istft(stft: Tensor, spectro_config: SpectroConfig) -> np.ndarray:
    """Run the inverse STFT for an audio spectrogram.

    Args:
        stft (Tensor): Complex STFT to invert.
        spectro_config (SpectroConfig): STFT configuration used to create ``stft``.

    Returns:
        Reconstructed waveform samples.
    """
    win_length = spectro_config.win_length or spectro_config.n_fft
    window_fn = getattr(torch, spectro_config.window, torch.hann_window)
    audio = torch.istft(
        torch.as_tensor(stft),
        n_fft=spectro_config.n_fft,
        hop_length=spectro_config.hop_length,
        win_length=win_length,
        window=window_fn(win_length),
    )
    return audio.detach().cpu().numpy()
