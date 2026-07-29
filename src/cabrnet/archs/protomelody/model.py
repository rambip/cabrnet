"""ProtoMelody top-level model."""

from __future__ import annotations

from typing import NamedTuple

import torch.nn.functional as F
from torch import Tensor, nn

from cabrnet.archs.generic.decision import CaBRNetClassifier
from cabrnet.archs.generic.model import CaBRNet
from cabrnet.archs.protomelody.decision import MelodyHead


class ForwardOutput(NamedTuple):
    """Outputs of :class:`ProtoMelody`.

    Attributes:
        logits (Tensor): Global per-class logits with shape ``(B, C)``.
        notes (Tensor): Sparse note probabilities with shape ``(B, N, T)``.
        melodies (Tensor): Per-melody offset scores with shape ``(B, M, T')``.
    """

    logits: Tensor
    notes: Tensor
    melodies: Tensor


class ProtoMelody(CaBRNet):
    """ProtoMelody model with a frozen Perch-based note extractor.

    Attributes:
        extractor (Module): Frozen Perch backbone and sparse note encoder.
        classifier (MelodyHead): Melody classifier operating on sparse note sequences.
    """

    classifier: MelodyHead

    def __init__(self, extractor: nn.Module, classifier: CaBRNetClassifier, compatibility_mode: bool = False) -> None:
        """Initializes the model.

        Args:
            extractor (Module): Perch backbone and sparse note encoder.
            classifier (CaBRNetClassifier): Candidate classifier.
            compatibility_mode (bool, optional): Legacy CaBRNet compatibility mode. Default: False.
        """
        if not isinstance(classifier, MelodyHead):
            raise TypeError(f"ProtoMelody requires MelodyHead, got {type(classifier).__name__}")
        super().__init__(extractor, classifier, compatibility_mode=compatibility_mode)
        self.loss_coefficients = {"classification": 1.0, "l1": 0.0}

    def train(self, mode: bool = True) -> ProtoMelody:
        """Sets train mode while keeping the configured frozen extractor in evaluation mode.

        Args:
            mode (bool, optional): Requested model train mode. Default: True.

        Returns:
            This model.
        """
        super().train(mode)
        self.extractor.eval()
        return self

    def forward(self, x: Tensor, **kwargs: object) -> ForwardOutput:
        """Computes global logits from input spectrograms.

        Args:
            x (Tensor): Input spectrograms with shape ``(B, 1, F, T)``.
            **kwargs: Additional extractor arguments.

        Returns:
            Global logits, sparse note map, and per-melody offset scores.
        """
        notes = self.extractor(x, **kwargs)
        if not isinstance(notes, Tensor) or notes.ndim != 3:
            raise ValueError("ProtoMelody extractor must return sparse notes shaped (B, N, T)")
        output = self.classifier(notes)
        return ForwardOutput(output.logits, notes, output.prototype_scores)

    def loss(self, model_output: ForwardOutput, label: Tensor, **kwargs: object) -> tuple[Tensor, dict[str, float]]:
        """Computes active-class multilabel classification and melody L1 losses.

        Args:
            model_output (ForwardOutput): Global logits and sparse note map.
            label (Tensor): Global multi-label targets with shape ``(B, C)``.
            **kwargs: Unused generic training arguments.

        Returns:
            Weighted loss and component statistics.
        """
        active_classes = self.classifier.active_class_indices
        logits = model_output.logits[:, active_classes]
        target = label[:, active_classes].to(dtype=logits.dtype)
        classification_loss = F.binary_cross_entropy_with_logits(logits, target)
        l1_loss = self.classifier.l1_regularization()
        loss = self.loss_coefficients["classification"] * classification_loss + self.loss_coefficients["l1"] * l1_loss
        return loss, {
            "loss": loss.item(),
            "loss/classification": classification_loss.item(),
            "loss/l1": l1_loss.item(),
        }
