"""Sparse concept autoencoder modules for ProtoMelody."""

from __future__ import annotations

from collections.abc import Mapping
from math import log
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

from cabrnet.core.utils.state_dict import state_dict_for


class ConceptEncoder(nn.Module):
    """Convolutional top-k encoder from Perch maps to raw note activations.

    Attributes:
        input_dim (int): Input channel count.
        freq_dim (int): Input frequency-bin count.
        feature_dim (int): Sparse feature count.
        k (int): Active features per time step.
        net (Conv2d): Temporal-map encoder.
        pre_bias (Parameter): Input-space centering bias.
        temperature (Tensor | None): Calibrated note-score temperature.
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
        self.net = nn.Conv2d(input_dim, feature_dim, kernel_size=(freq_dim, 1))
        self.pre_bias = nn.Parameter(torch.zeros(input_dim, freq_dim))
        self.temperature: Tensor | None
        self.register_buffer("temperature", None)

    def dense_codes(self, features: Tensor) -> Tensor:
        """Computes dense per-frame activations.

        Args:
            features (Tensor): Perch feature maps.

        Returns:
            Dense activations shaped ``(B, N, T)``.
        """
        if features.ndim == 3:
            features = features.unsqueeze(-1)
        self._validate_features(features)
        features = features - self.pre_bias[None, :, :, None]
        return self.net(features).squeeze(2)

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
        """Encodes Perch maps into raw sparse note activations.

        Args:
            features (Tensor): Perch feature maps.

        Returns:
            Sparse note activations.
        """
        return self.sparsify(self.dense_codes(features))

    @torch.no_grad()
    def calibrate_scores(self, activations: Tensor) -> Tensor:
        """Fits the score temperature from positive sparse activations.

        Args:
            activations (Tensor): Uncalibrated sparse activations.

        Returns:
            Fitted temperature, for which the median nonzero score is 0.5.

        Raises:
            ValueError: If no positive sparse activations are provided.
        """
        nonzero = activations[activations > 0]
        if nonzero.numel() == 0:
            raise ValueError("Cannot calibrate note scores without positive sparse activations.")
        self.temperature = nonzero.median() / log(2)
        return self.temperature

    epilogue = calibrate_scores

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
        encoder_state_dict = state_dict_for(state_dict, "encoder")
        if encoder_state_dict is state_dict:
            for module_path in (
                "extractor.convnet.add_on.sae.encoder",
                "extractor.add_on.sae.encoder",
                "extractor.add_on.0.encoder",
            ):
                encoder_state_dict = state_dict_for(state_dict, module_path)
                if encoder_state_dict is not state_dict:
                    break
        if encoder_state_dict is state_dict:
            native_keys = {*self.state_dict(), "temperature"}
            encoder_state_dict = {key: value for key, value in state_dict.items() if key in native_keys}
        return super().load_state_dict(encoder_state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Initializes the optional calibration buffer before loading an exported encoder."""
        temperature_key = f"{prefix}temperature"
        if temperature_key in state_dict and self.temperature is None:
            self.temperature = torch.empty_like(state_dict[temperature_key])
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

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


class NormalizedConceptEncoder(ConceptEncoder):
    """Sparse concept encoder that converts raw activations into note scores."""

    def forward(self, features: Tensor) -> Tensor:
        """Encodes Perch maps into calibrated note scores.

        Args:
            features (Tensor): Perch feature maps.

        Returns:
            Calibrated note scores.

        """
        assert self.temperature is not None, "NormalizedConceptEncoder must be loaded from an epilogued SAE."
        codes = super().forward(features)
        return -torch.expm1(-codes / self.temperature)

    def load_state_dict(
        self, state_dict: Mapping[str, Tensor], strict: bool = True, assign: bool = False
    ) -> torch.nn.modules.module._IncompatibleKeys:
        """Loads calibrated encoder weights extracted from an SAE state dictionary.

        Args:
            state_dict (Mapping[str, Tensor]): Full SAE or encoder state dictionary.
            strict (bool, optional): Enforces exact key matching. Default: True.
            assign (bool, optional): Assigns tensors instead of copying. Default: False.

        Returns:
            State-dict loading result.

        Raises:
            ValueError: If the SAE state does not contain an epilogue temperature.
        """
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if self.temperature is None:
            raise ValueError("NormalizedConceptEncoder requires an SAE state with an epilogue temperature.")
        return result


class ConceptDecoder(nn.Module):
    """Convolutional decoder from note sequences to Perch maps.

    Attributes:
        input_dim (int): Output channel count.
        freq_dim (int): Output frequency-bin count.
        feature_dim (int): Sparse feature count.
        net (ConvTranspose2d): Per-frame map decoder.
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
        self.net = nn.ConvTranspose2d(feature_dim, input_dim, kernel_size=(freq_dim, 1))

    def forward(self, codes: Tensor) -> Tensor:
        """Decodes note activations into Perch maps.

        Args:
            codes (Tensor): Sparse note activations.

        Returns:
            Decoded Perch feature maps.
        """
        if codes.ndim != 3 or codes.shape[1] != self.feature_dim:
            raise ValueError(f"Expected codes shaped (B,{self.feature_dim},T), got {tuple(codes.shape)}.")
        return self.net(codes.unsqueeze(2))


class ConceptAutoencoderHead(nn.Module):
    """Paired sparse autoencoder training head.

    Note that all weights and biases are untied between the encoder and decoder.
    This is not obvious, since pre_bias can sometimes be shared between encoder and decoder.

    Attributes:
        encoder (ConceptEncoder): Sparse frame encoder.
        decoder (ConvTranspose2d): Perch-map decoder.
        active_this_epoch (Tensor): Features activated in the current epoch.
    """

    def __init__(
        self,
        input_dim: int,
        freq_dim: int,
        feature_dim: int,
        k: int,
        k_aux: int,
    ) -> None:
        """Initializes the autoencoder head.

        Args:
            input_dim (int): Input channel count.
            freq_dim (int): Input frequency-bin count.
            feature_dim (int): Sparse feature count.
            k (int): Active features per time step.
            k_aux (int): Auxiliary active dead features per time step.
        """
        super().__init__()
        if k_aux < 1:
            raise ValueError("k_aux must be positive.")
        self.input_dim = input_dim
        self.freq_dim = freq_dim
        self.feature_dim = feature_dim
        self.k = k
        self.k_aux = k_aux
        self.encoder = ConceptEncoder(input_dim, freq_dim, feature_dim, k)
        self.decoder = ConceptDecoder(input_dim, freq_dim, feature_dim)
        self.active_this_epoch: Tensor
        self.register_buffer("active_this_epoch", torch.zeros(feature_dim, dtype=torch.bool))

    def loss(
        self,
        encoded: tuple[Tensor, ...],
        decoded: tuple[Tensor, ...],
        target: tuple[Tensor, ...],
        reconstruction: Literal["auto", "cross"] = "auto",
        loss_coefficients: Mapping[str, float] | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Computes the loss and statistics for the reconstruction.

        Args:
            encoded (tuple[Tensor, ...]): Sparse activations for all input components.
            decoded (tuple[Tensor, ...]): Decoded feature maps for all input components.
            target (tuple[Tensor, ...]): Ordered input feature maps.
            reconstruction (Literal["auto", "cross"], optional): Whether the reference encoding reconstructs the
                reference or altered feature map. Default: "auto".
            loss_coefficients (Mapping[str, float] | None, optional): Auxiliary loss coefficients. Default: None.

        Returns:
            Total loss and scalar loss statistics.
        """
        if len(encoded) != 2 or len(decoded) != 2 or len(target) != 2:
            raise ValueError("ConceptAutoencoderHead requires exactly reference and altered input components.")
        reference, altered = target
        if reference.ndim == 3:
            reference = reference.unsqueeze(-1)
        if altered.ndim == 3:
            altered = altered.unsqueeze(-1)
        reconstructed_reference, reconstructed_altered = decoded
        for codes in encoded:
            if codes.ndim != 3 or codes.shape[1] != self.feature_dim:
                raise ValueError(
                    f"Expected encoded activations shaped (B,{self.feature_dim},T), got {tuple(codes.shape)}."
                )
        if reconstructed_reference.shape != reference.shape or reconstructed_altered.shape != altered.shape:
            raise ValueError("Decoded maps must match their corresponding input feature maps.")
        del reconstructed_altered
        reconstruction_targets = {"auto": reference, "cross": altered}
        if reconstruction not in reconstruction_targets:
            raise ValueError(f"Unknown reconstruction mode {reconstruction!r}.")
        reconstruction_loss = F.mse_loss(reconstructed_reference, reconstruction_targets[reconstruction])
        aux_loss = self._auxiliary_loss(
            reconstruction_targets[reconstruction] - reconstructed_reference,
            self.encoder.dense_codes(reference),
        )
        auxiliary_coefficient = (loss_coefficients or {}).get("auxiliary", 0.0)
        total = reconstruction_loss + auxiliary_coefficient * aux_loss
        return total, {
            "loss": total.item(),
            "reconstruction_loss": reconstruction_loss.item(),
            "aux_loss": aux_loss.item(),
            "dead_fraction": self.dead_fraction().item(),
        }

    def dead_fraction(self) -> Tensor:
        """Returns the fraction of features inactive during the current epoch.

        Returns:
            Scalar dead-feature fraction.
        """
        return torch.logical_not(self.active_this_epoch).float().mean()

    @torch.no_grad()
    def epilogue(self, loader: DataLoader, device: str | torch.device) -> dict[str, float]:
        """Calibrates the exported note scores after autoencoder training.

        Args:
            loader (DataLoader): Validation loader yielding reference and altered feature maps.
            device (str | device): Calibration device.

        Returns:
            Epilogue statistics.
        """
        positive_activations = []
        self.eval()
        for inputs, _ in loader:
            reference = inputs[0].to(device)
            codes = self.encoder(reference)
            positive = codes[codes > 0]
            if positive.numel():
                positive_activations.append(positive.cpu())
        if not positive_activations:
            raise RuntimeError("Could not calibrate note scores: no positive reference activations.")
        temperature = self.encoder.epilogue(torch.cat(positive_activations))
        return {"temperature": temperature.item()}

    @torch.no_grad()
    def _training_batch_hook(self, codes: tuple[Tensor, ...]) -> None:
        """Updates sparse-feature activity statistics.

        Args:
            codes (tuple[Tensor, ...]): Detached sparse code tensors for all input components.
        """
        if not codes:
            raise ValueError("At least one sparse code tensor is required.")
        for code in codes:
            if code.ndim != 3 or code.shape[1] != self.feature_dim:
                raise ValueError(f"Expected codes shaped (B,{self.feature_dim},T), got {tuple(code.shape)}.")
        active = torch.cat([code.detach().gt(0) for code in codes], dim=0)
        self.active_this_epoch |= active.any(dim=(0, 2))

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
