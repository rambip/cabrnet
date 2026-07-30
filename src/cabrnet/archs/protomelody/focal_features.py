"""Focal Perch feature-pair extraction for ProtoMelody autoencoder training."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from cabrnet.core.audio.noise import ColoredNoise
from cabrnet.core.audio.spectrogram import SpectrogramImage


class FocalFeaturePairExtractor(nn.Module):
    """Builds paired focal Perch features directly from complex STFT batches.

    Attributes:
        convnet (Module): Frozen Perch feature-extraction graph.
        spectrogram_image (SpectrogramImage): Perch input frontend.
        noise (ColoredNoise): Independent pink-noise generator.
    """

    def __init__(self, convnet: nn.Module, **config: Any) -> None:
        """Initializes paired focal feature extraction.

        Args:
            convnet (Module): Frozen Perch feature-extraction graph.
            **config: Parameters declared in ``extract.yml``.
        """
        super().__init__()
        n_fft = config.get("n_fft", 1024)
        sample_rate = config.get("sample_rate", 32000)
        n_bands = config.get("n_bands", 128)
        hop_length = config.get("hop_length", 320)
        duration = config.get("duration", 0.25)
        width = config.get("width", 500)
        noise_ratio = config.get("noise_ratio", 1.0)
        probability = config.get("probability", 0.9)
        if duration <= 0:
            raise ValueError("duration must be positive.")
        self.convnet = convnet
        self.duration_frames = duration * sample_rate / hop_length
        self.spectrogram_image = SpectrogramImage(
            n_fft=n_fft,
            sample_rate=sample_rate,
            n_bands=n_bands,
            f_min=0.0,
            f_max=sample_rate / 2,
            power=1.0,
            frequency_scale="mel",
            mel_norm="slaney",
            magnitude_scale="log",
            amin=1e-5,
            final_scaling=0.1,
        )
        self.noise = ColoredNoise(
            n_fft=n_fft,
            width=width,
            hop_length=hop_length,
            color="pink",
            noise_ratio=noise_ratio,
            probability=probability,
        )

    @staticmethod
    def _unwrap_features(output: Tensor | dict[str, Tensor]) -> Tensor:
        """Returns the sole configured Perch feature map.

        Args:
            output (Tensor | dict[str, Tensor]): Feature-graph output.

        Returns:
            Perch feature map.
        """
        if isinstance(output, dict):
            if len(output) != 1:
                raise ValueError(f"Expected one configured backbone feature map, got {list(output)}.")
            output = next(iter(output.values()))
        if not isinstance(output, Tensor):
            raise TypeError(f"Backbone feature extractor returned {type(output).__name__}, not a tensor.")
        return output

    @staticmethod
    def _select_nearest(features: Tensor, focal_time: Tensor, input_width: int) -> Tensor:
        """Selects the nearest Perch feature frame for each focal STFT time.

        Args:
            features (Tensor): Perch maps shaped ``(B, N, F, T)``.
            focal_time (Tensor): Selected STFT frame indices shaped ``(B,)``.
            input_width (int): Width of the STFT time grid.

        Returns:
            Focal Perch features shaped ``(B, N, F, 1)``.
        """
        if features.ndim != 4:
            raise ValueError(f"Expected Perch maps shaped (B, N, F, T), got {tuple(features.shape)}.")
        feature_time = torch.round((focal_time + 0.5) * features.shape[-1] / input_width - 0.5).long()
        feature_time = feature_time.clamp(0, features.shape[-1] - 1)
        batch_index = torch.arange(features.shape[0], device=features.device)
        return features.permute(0, 3, 1, 2)[batch_index, feature_time].unsqueeze(-1).contiguous()

    def forward(self, stft: Tensor, label: Tensor) -> tuple[tuple[Tensor, Tensor], Tensor]:
        """Returns focal reference and altered Perch features with their labels.

        Args:
            stft (Tensor): Complex STFT batch shaped ``(B, F, T)``.
            label (Tensor): Batch class labels.

        Returns:
            Reference and altered focal features, then labels.
        """
        if not torch.is_complex(stft) or stft.ndim != 3:
            raise ValueError("FocalFeaturePairExtractor expects complex STFTs shaped (B, F, T).")
        energy = stft.abs().square().sum(dim=1)
        top_count = max(1, math.ceil(stft.shape[-1] * 0.25))
        candidates = energy.topk(top_count, dim=-1).indices
        candidate_index = torch.randint(top_count, (stft.shape[0],), device=stft.device)
        focal_time = candidates.gather(1, candidate_index[:, None]).squeeze(1)
        frames = torch.arange(stft.shape[-1], device=stft.device, dtype=stft.real.dtype)
        envelope = torch.exp(-0.5 * ((frames[None] - focal_time[:, None]) / self.duration_frames).square())
        reference, altered = stft, stft * envelope[:, None]
        reference, altered = self.noise(reference), self.noise(altered)
        reference_features = self._unwrap_features(self.convnet(self.spectrogram_image(reference).unsqueeze(1)))
        altered_features = self._unwrap_features(self.convnet(self.spectrogram_image(altered).unsqueeze(1)))
        return (
            self._select_nearest(reference_features, focal_time, stft.shape[-1]),
            self._select_nearest(altered_features, focal_time, stft.shape[-1]),
        ), label
