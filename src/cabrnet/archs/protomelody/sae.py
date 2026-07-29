"""Sparse concept autoencoder modules for ProtoMelody."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConceptEncoder(nn.Module):
    """Convolutional top-k encoder from Perch maps to note sequences.

    Attributes:
        input_dim (int): Input channel count.
        freq_dim (int): Input frequency-bin count.
        feature_dim (int): Sparse feature count.
        k (int): Active features per time step.
        net (Conv2d): Temporal-map encoder.
        pre_bias (Parameter): Input-space centering bias.
    """

    def __init__(self, input_dim: int, freq_dim: int, feature_dim: int, k: int) -> None:
        """Initializes the encoder.

        Args:
            input_dim (int): Input channel count.
            freq_dim (int): Input frequency-bin count.
            feature_dim (int): Sparse feature count.
            k (int): Active features per time step.
        """
        super().__init__()
        if min(input_dim, freq_dim, feature_dim, k) < 1:
            raise ValueError("input_dim, freq_dim, feature_dim, and k must be positive.")
        self.input_dim = input_dim
        self.freq_dim = freq_dim
        self.feature_dim = feature_dim
        self.k = k
        self.net = nn.Conv2d(freq_dim, feature_dim, kernel_size=(input_dim, 1))
        self.pre_bias = nn.Parameter(torch.zeros(input_dim, freq_dim))

    def dense_codes(self, features: Tensor) -> Tensor:
        """Computes dense per-frame activations.

        Args:
            features (Tensor): Perch feature maps.

        Returns:
            Dense activations shaped ``(B, N, T)``.
        """
        self._validate_features(features)
        features = features - self.pre_bias[None, :, :, None]
        return self.net(features.transpose(1, 2)).squeeze(2)

    def sparsify(self, preactivations: Tensor) -> Tensor:
        """Keeps the positive top-k activations.

        Args:
            preactivations (Tensor): Dense activations.

        Returns:
            Sparse activations.
        """
        values, indices = preactivations.topk(min(self.k, self.feature_dim), dim=1)
        return F.relu(torch.zeros_like(preactivations).scatter_(1, indices, values))

    def forward(self, features: Tensor) -> Tensor:
        """Encodes Perch maps into sparse note activations.

        Args:
            features (Tensor): Perch feature maps.

        Returns:
            Sparse note activations.
        """
        return self.sparsify(self.dense_codes(features))

    def load_state_dict(
        self, state_dict: Mapping[str, Tensor], strict: bool = True, assign: bool = False
    ) -> torch.nn.modules.module._IncompatibleKeys:
        """Loads native or autoencoder-prefixed encoder weights.

        Args:
            state_dict (Mapping[str, Tensor]): Candidate encoder weights.
            strict (bool, optional): Enforces exact key matching. Default: True.
            assign (bool, optional): Assigns tensors instead of copying. Default: False.

        Returns:
            State-dict loading result.
        """
        if any(key.startswith("encoder.") for key in state_dict):
            encoder_state_dict = {
                key.removeprefix("encoder."): value for key, value in state_dict.items() if key.startswith("encoder.")
            }
        else:
            encoder_state_dict = {key: value for key, value in state_dict.items() if key in self.state_dict()}
        return super().load_state_dict(encoder_state_dict, strict=strict, assign=assign)

    def _validate_features(self, features: Tensor) -> tuple[int, int, int, int]:
        """Validates Perch map dimensions.

        Args:
            features (Tensor): Candidate Perch feature maps.

        Returns:
            Validated feature-map shape.
        """
        if features.ndim != 4:
            raise ValueError(
                f"Expected feature maps shaped (B,{self.input_dim},{self.freq_dim},T), got {tuple(features.shape)}."
            )
        batch_size, channels, frequencies, steps = features.shape
        if channels != self.input_dim or frequencies != self.freq_dim:
            raise ValueError(
                f"Expected feature maps shaped (B,{self.input_dim},{self.freq_dim},T), got {tuple(features.shape)}."
            )
        return batch_size, channels, frequencies, steps


class ConceptDecoder(nn.Module):
    """Convolutional decoder from note sequences to Perch maps.

    Attributes:
        input_dim (int): Output channel count.
        freq_dim (int): Output frequency-bin count.
        feature_dim (int): Sparse feature count.
        net (ConvTranspose2d): Temporal-map decoder.
    """

    def __init__(self, input_dim: int, freq_dim: int, feature_dim: int) -> None:
        """Initializes the decoder.

        Args:
            input_dim (int): Output channel count.
            freq_dim (int): Output frequency-bin count.
            feature_dim (int): Sparse feature count.
        """
        super().__init__()
        self.input_dim = input_dim
        self.freq_dim = freq_dim
        self.feature_dim = feature_dim
        self.net = nn.ConvTranspose2d(feature_dim, freq_dim, kernel_size=(input_dim, 1))

    def forward(self, codes: Tensor) -> Tensor:
        """Decodes note activations into Perch maps.

        Args:
            codes (Tensor): Sparse note activations.

        Returns:
            Decoded Perch feature maps.
        """
        if codes.ndim != 3 or codes.shape[1] != self.feature_dim:
            raise ValueError(f"Expected codes shaped (B,{self.feature_dim},T), got {tuple(codes.shape)}.")
        return self.net(codes.unsqueeze(2)).transpose(1, 2)


class ConceptAutoencoderHead(nn.Module):
    """Paired sparse autoencoder training head.

    Note that all weights and biases are untied between the encoder and decoder.
    This is not obvious, since pre_bias can sometimes be shared between encoder and decoder.

    Attributes:
        encoder (ConceptEncoder): Sparse frame encoder.
        decoder (ConvTranspose2d): Perch-map decoder.
        active_this_epoch (Tensor): Features activated in the current epoch.
        act_freq (Tensor): Smoothed activation frequencies.
    """

    def __init__(
        self,
        input_dim: int,
        freq_dim: int,
        feature_dim: int,
        k: int,
        k_aux: int,
        activity_momentum: float = 0.99,
    ) -> None:
        """Initializes the autoencoder head.

        Args:
            input_dim (int): Input channel count.
            freq_dim (int): Input frequency-bin count.
            feature_dim (int): Sparse feature count.
            k (int): Active features per time step.
            k_aux (int): Auxiliary active dead features per time step.
            activity_momentum (float, optional): Activity EMA momentum. Default: 0.99.
        """
        super().__init__()
        if k_aux < 1:
            raise ValueError("k_aux must be positive.")
        if not 0 <= activity_momentum < 1:
            raise ValueError("activity_momentum must be in [0, 1).")
        self.input_dim = input_dim
        self.freq_dim = freq_dim
        self.feature_dim = feature_dim
        self.k = k
        self.k_aux = k_aux
        self.activity_momentum = activity_momentum
        self.encoder = ConceptEncoder(input_dim, freq_dim, feature_dim, k)
        self.decoder = ConceptDecoder(input_dim, freq_dim, feature_dim)
        self.active_this_epoch: Tensor
        self.register_buffer("active_this_epoch", torch.zeros(feature_dim, dtype=torch.bool))
        self.register_buffer("act_freq", torch.zeros(feature_dim))

    def loss(
        self,
        encoded: Tensor,
        decoded: Tensor,
        target: Tensor,
        lambda_reconstruct: float,
        lambda_cross_reconstruct: float,
        lambda_aux: float,
    ) -> tuple[Tensor, dict[str, float]]:
        """Computes the loss and statistics for the reconstruction.

        This SAE can support 2 different objectives:
            1. auto-encoder, the input vector is reconstructed from the intermediary code.
            2. cross-encoder: a target vector is reconstructed from an input vector.

        The total loss is the sum of these 2 modes. One auxiliary loss is applied to both to avoid dead features.

        Args:
            encoded (Tensor): Sparse note activations.
            decoded (Tensor): Decoded feature maps.
            target (Tensor): Ordered reference and altered feature maps.
            lambda_reconstruct (float): Reference reconstruction coefficient.
            lambda_cross_reconstruct (float): Cross-reconstruction coefficient.
            lambda_aux (float): Dead-feature auxiliary coefficient.

        Returns:
            Total loss and scalar loss statistics.
        """
        if target.shape[0] % 2:
            raise ValueError("Paired SAE batches must contain an even number of feature maps.")
        if encoded.ndim != 3 or encoded.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected encoded activations shaped (B,{self.feature_dim},T), got {tuple(encoded.shape)}."
            )
        if decoded.shape != target.shape:
            raise ValueError(f"Expected decoded maps shaped {tuple(target.shape)}, got {tuple(decoded.shape)}.")
        reference, altered = target.chunk(2)
        reconstructed_reference, reconstructed_altered = decoded.chunk(2)
        reconstruct_loss = F.mse_loss(reconstructed_reference, reference)
        cross_reconstruct_loss = F.mse_loss(reconstructed_altered, reference)
        self_aux_loss = self._auxiliary_loss(
            reference - reconstructed_reference,
            self.encoder.dense_codes(reference),
        )
        cross_aux_loss = self._auxiliary_loss(
            reference - reconstructed_altered,
            self.encoder.dense_codes(altered),
        )
        reconstruction_weight = lambda_reconstruct + lambda_cross_reconstruct
        aux_loss = (
            (lambda_reconstruct * self_aux_loss + lambda_cross_reconstruct * cross_aux_loss) / reconstruction_weight
            if reconstruction_weight
            else target.new_zeros(())
        )
        total = (
            lambda_reconstruct * reconstruct_loss
            + lambda_cross_reconstruct * cross_reconstruct_loss
            + lambda_aux * aux_loss
        )
        return total, {
            "loss": total.item(),
            "reconstruct_loss": reconstruct_loss.item(),
            "cross_reconstruct_loss": cross_reconstruct_loss.item(),
            "aux_loss": aux_loss.item(),
        }

    @torch.no_grad()
    def _training_batch_hook(self, codes: Tensor) -> None:
        """Updates sparse-feature activity statistics.

        Args:
            codes (Tensor): Detached sparse code batch.
        """
        if codes.ndim != 3 or codes.shape[1] != self.feature_dim:
            raise ValueError(f"Expected codes shaped (B,{self.feature_dim},T), got {tuple(codes.shape)}.")
        active = codes.detach().gt(0)
        self.active_this_epoch |= active.any(dim=(0, 2))
        activity = active.float().mean(dim=(0, 2))
        self.act_freq = self.act_freq * self.activity_momentum + activity * (1 - self.activity_momentum)

    @torch.no_grad()
    def _training_epoch_start_hook(self) -> None:
        """Resets the epoch-local activity mask."""
        self.active_this_epoch = torch.zeros_like(self.active_this_epoch)

    def _auxiliary_loss(self, residual: Tensor, preactivations: Tensor) -> Tensor:
        """Classical auxiliary loss from "Scaling and evaluating sparse autoencoders"
        The residual (the difference between the target and the reconstruction) is approximated
        using the coefficients of the dead features (features that did not fire in the last batch).

        Args:
            residual (Tensor): Detached reconstruction residual.
            preactivations (Tensor): Reference dense activations.

        Returns:
            Auxiliary reconstruction loss.
        """
        dead_features = torch.logical_not(self.active_this_epoch).nonzero(as_tuple=True)[0]
        if dead_features.numel() == 0:
            return residual.new_zeros(())
        dead_preactivations = preactivations[:, dead_features]
        values, indices = dead_preactivations.topk(min(self.k_aux, dead_features.numel()), dim=1)
        auxiliary_codes = F.relu(torch.zeros_like(preactivations).scatter_(1, dead_features[indices], values))
        reconstructed_residual = self.decoder(auxiliary_codes)
        return F.mse_loss(reconstructed_residual, residual.detach())

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> "ConceptAutoencoderHead":
        """Builds an autoencoder from its configuration.

        Args:
            cls (type[ConceptAutoencoderHead]): Autoencoder class.
            config (dict[str, Any]): Autoencoder configuration.

        Returns:
            Configured autoencoder head.
        """
        return cls(**config.get("params", config))
