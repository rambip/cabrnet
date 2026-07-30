"""Helpers to compute attribution on spectrograms."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
import torchaudio
from torch import Tensor, nn
from torchvision.transforms import GaussianBlur

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.attribution.attribute import attribute_prototypes
from cabrnet.core.audio.datasets import SpectroConfig
from cabrnet.core.visualization.postprocess import post_process


def compute_attribution(
    model: CaBRNet,
    algorithm: Literal["saliency", "prp", "randgrad", "ig"],
    complex_stft: Tensor,
    proto_idx: int,
    device: torch.device,
    augmentor: nn.Module,
    transform: nn.Module,
    location: tuple[int, int] | str | None,
    attribution_params: dict[str, Any],
) -> np.ndarray:
    r"""Computes a normalized 2D attribution map for one prototype/note.

    Shared by ``SpectrogramDepictor`` (renders it as an image) and ``SpectroAudioDepictor``
    (renders it as reconstructed audio) so the two depictors can never drift apart on how
    attribution is actually computed.

    Args:
        model (CaBRNet): Model containing the target prototype.
        algorithm (str): Attribution algorithm to use.
        complex_stft (Tensor): Complex STFT to attribute.
        proto_idx (int): Target prototype/note index.
        device (torch.device): Device used for attribution.
        augmentor (Module): Noise augmentor used by the attribution algorithm.
        transform (Module): Post-augmentation transform mapping a complex STFT to model input.
        location (tuple[int, int] | str | None): Target location, "max", or None.
        attribution_params (dict[str, Any]): Post-processing parameters (see ``post_process``).

    Returns:
        Two-dimensional normalized attribution map.
    """
    image = attribute_prototypes(
        model=model,
        algorithm=algorithm,
        input_tensor=complex_stft,
        proto_idx=proto_idx,
        location=location,
        device=device,
        augmentors=[augmentor],
        post_augmentation_transform=transform,
    )
    return post_process(
        array=image,
        img_shape=(image.shape[2], image.shape[1]),
        img_tensor=torch.tensor(image),
        resize=True,
        normalize=True,
        **attribution_params,
    )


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
