"""ProtoMelody trained to imitate Perch v2 (knowledge distillation on the melody head).

The student is an unmodified :class:`ProtoMelody`. Only the loss changes: instead of the
BirdSet multi-hot labels, the classification target is the frozen Perch v2 teacher's
per-class probability ``sigmoid(perch_logits)`` on the same (possibly augmented) input,
for the student's active classes.

Perch v2 outputs are mapped to BirdSet/XCL classes through their eBird 2021 codes, using
``perch_v2_ebird_classes.csv`` (one row per Perch output, shipped as an asset of the official
SavedModel; mirrored at https://huggingface.co/cgeorgiaw/Perch, ``assets/``).

The teacher is deliberately *not* registered as a submodule: checkpoints of this model are
plain ProtoMelody checkpoints and load into :class:`ProtoMelody` unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from cabrnet.archs.generic.decision import CaBRNetClassifier
from cabrnet.archs.protomelody.model import ProtoMelody
from cabrnet.archs.protomelody.perch_v2 import PerchModel
from cabrnet.datasets.birdset_classes import BIRD_NAMES_XENOCANTO

# ``top_arch`` receives no parameters from the model configuration, so file locations come from
# the environment, defaulting to the layout produced by tools/download_models.py.
PERCH_WEIGHTS_ENV = "PROTOMELODY_PERCH_WEIGHTS"
PERCH_EBIRD_CLASSES_ENV = "PROTOMELODY_PERCH_EBIRD_CLASSES"
_DEFAULT_PERCH_WEIGHTS = Path("trained_models/perch_v2.pth")
_DEFAULT_PERCH_EBIRD_CLASSES = Path("trained_models/perch_v2_assets/assets/perch_v2_ebird_classes.csv")


class DistillForwardOutput(NamedTuple):
    """Outputs of :class:`ProtoMelodyPerchDistill` (ProtoMelody outputs plus teacher logits).

    Attributes:
        logits (Tensor): Student per-class logits ``(B, C)``.
        notes (Tensor): Sparse note probabilities ``(B, N, T)``.
        melodies (Tensor): Per-melody offset scores ``(B, M, T')``.
        teacher_logits (Tensor): Perch v2 logits gathered on the student's active classes ``(B, A)``.
    """

    logits: Tensor
    notes: Tensor
    melodies: Tensor
    teacher_logits: Tensor


def perch_indices_for_xcl(xcl_indices: Tensor, ebird_classes_csv: Path) -> Tensor:
    """Maps XCL class indices to Perch v2 output indices through eBird codes.

    Args:
        xcl_indices (Tensor): XCL class indices.
        ebird_classes_csv (Path): ``perch_v2_ebird_classes.csv`` (column ``ebird2021``).

    Returns:
        Perch output index for every requested XCL class.

    Raises:
        KeyError: If a requested class has no Perch output.
    """
    codes = pd.read_csv(ebird_classes_csv)["ebird2021"].tolist()
    perch_index = {code: i for i, code in enumerate(codes) if code != "no_ebird_code"}
    wanted = [BIRD_NAMES_XENOCANTO[int(i)] for i in xcl_indices]
    missing = [code for code in wanted if code not in perch_index]
    if missing:
        raise KeyError(f"{len(missing)} active classes have no Perch v2 output, e.g. {missing[:5]}")
    return torch.tensor([perch_index[code] for code in wanted], dtype=torch.long)


class RestrictedPerchTeacher(nn.Module):
    """Frozen Perch v2 computing logits only for a subset of its output classes.

    About 80% of Perch v2's cost is its prototype classifier (14,795 classes x 4 prototypes, compared
    at every spatial position). Keeping only the needed classes gives exactly the same logits for
    them at a fraction of the cost (see ``perch_v2.ProtoPNetHead.forward``).
    """

    def __init__(self, perch: PerchModel, class_indices: Tensor) -> None:
        """Slices the classifier of a loaded Perch v2 model.

        Args:
            perch (PerchModel): Loaded Perch v2 model.
            class_indices (Tensor): Perch output indices to keep.
        """
        super().__init__()
        self.backbone = perch.backbone
        head = perch.classifier
        self.prototypes = nn.Parameter(head.prototypes.detach()[class_indices].clone())
        self.kernel = nn.Parameter(head.kernel.detach()[class_indices].clone())
        self.bias = nn.Parameter(head.bias.detach()[class_indices].clone())

    def forward(self, x: Tensor) -> Tensor:
        """Same computation as PerchModel.forward, on the kept classes only.

        Args:
            x (Tensor): Input spectrograms ``(B, 1, F, T)``.

        Returns:
            Logits ``(B, len(class_indices))``.
        """
        embedding = self.backbone(x)
        normalized_embedding = embedding / (embedding.norm(dim=1, keepdim=True) + 1e-5)
        similarities = torch.einsum("bdhw,cdp->bhwcp", normalized_embedding, self.prototypes).amax(dim=(1, 2))
        return (similarities * self.kernel.clamp_min(0)).sum(dim=-1) + self.bias


class ProtoMelodyPerchDistill(ProtoMelody):
    """ProtoMelody whose classification loss imitates a frozen Perch v2 teacher."""

    perch_indices: Tensor

    def __init__(self, extractor: nn.Module, classifier: CaBRNetClassifier, compatibility_mode: bool = False) -> None:
        """Initializes the student and loads the frozen teacher.

        Args:
            extractor (Module): Perch backbone and sparse note encoder.
            classifier (CaBRNetClassifier): Melody head.
            compatibility_mode (bool, optional): Legacy CaBRNet compatibility mode. Default: False.
        """
        super().__init__(extractor, classifier, compatibility_mode=compatibility_mode)
        weights = Path(os.environ.get(PERCH_WEIGHTS_ENV, _DEFAULT_PERCH_WEIGHTS))
        ebird_csv = Path(os.environ.get(PERCH_EBIRD_CLASSES_ENV, _DEFAULT_PERCH_EBIRD_CLASSES))
        perch = PerchModel()
        perch.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        perch_indices = perch_indices_for_xcl(self.classifier.active_class_indices.cpu(), ebird_csv)
        teacher = RestrictedPerchTeacher(perch, perch_indices).eval().requires_grad_(False)
        # Bypass nn.Module registration: not in state_dict(), parameters() or the optimizer.
        object.__setattr__(self, "_teacher", teacher)
        self.register_buffer("perch_indices", perch_indices, persistent=False)

    def teacher_logits(self, x: Tensor) -> Tensor:
        """Returns frozen Perch v2 logits on the student's active classes.

        Args:
            x (Tensor): Input spectrograms ``(B, 1, F, T)``.

        Returns:
            Teacher logits ``(B, A)``.
        """
        teacher: RestrictedPerchTeacher = self._teacher  # type: ignore[assignment]
        if next(teacher.parameters()).device != x.device:
            teacher.to(x.device)
        with torch.no_grad():
            return teacher(x)

    def forward(self, x: Tensor, **kwargs: object) -> DistillForwardOutput:
        """Computes student outputs and the teacher logits for the same input.

        Args:
            x (Tensor): Input spectrograms ``(B, 1, F, T)``.
            **kwargs: Additional extractor arguments.

        Returns:
            Student outputs and teacher logits.
        """
        output = super().forward(x, **kwargs)
        return DistillForwardOutput(output.logits, output.notes, output.melodies, self.teacher_logits(x))

    def loss(
        self, model_output: DistillForwardOutput, label: Tensor, **kwargs: object
    ) -> tuple[Tensor, dict[str, float]]:
        """BCE between student logits and teacher probabilities on active classes, plus melody L1.

        The label-based BCE is reported (not optimized) so both training objectives can be compared.

        Args:
            model_output (DistillForwardOutput): Student outputs and teacher logits.
            label (Tensor): Multi-hot BirdSet targets ``(B, C)`` (monitoring only).
            **kwargs: Unused generic training arguments.

        Returns:
            Weighted loss and component statistics.
        """
        active = self.classifier.active_class_indices
        logits = model_output.logits[:, active]
        soft_target = model_output.teacher_logits.sigmoid().to(dtype=logits.dtype)
        distill_loss = F.binary_cross_entropy_with_logits(logits, soft_target, reduction="none").sum(dim=1).mean()
        with torch.no_grad():
            hard_target = label[:, active].to(dtype=logits.dtype)
            label_loss = F.binary_cross_entropy_with_logits(logits, hard_target, reduction="none").sum(dim=1).mean()
        l1_loss = self.classifier.l1_regularization()
        loss = self.loss_coefficients["classification"] * distill_loss + self.loss_coefficients["l1"] * l1_loss
        return loss, {
            "loss": loss.item(),
            "loss/distillation": distill_loss.item(),
            "loss/classification": label_loss.item(),
            "loss/l1": l1_loss.item(),
        }
