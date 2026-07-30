"""ProtoMelody top-level model."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from loguru import logger
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from cabrnet.archs.generic.decision import CaBRNetClassifier
from cabrnet.archs.generic.model import CaBRNet
from cabrnet.archs.protomelody.decision import MelodyHead
from cabrnet.archs.protomelody.sae import ConceptEncoder
from cabrnet.core.utils.data import get_dataloader_indices
from cabrnet.core.utils.optimizers import OptimizerManager
from cabrnet.datasets.birdset import BirdSetSpectroDataset


def _unwrap_feature_map(output: Tensor | dict[str, Tensor]) -> Tensor:
    """Returns the sole configured Perch feature map.

    Args:
        output (Tensor | dict[str, Tensor]): Perch convolutional output.

    Returns:
        Perch feature map.
    """
    if isinstance(output, dict):
        if len(output) != 1:
            raise ValueError(f"Expected one configured Perch feature map, got {list(output)}.")
        output = next(iter(output.values()))
    if not isinstance(output, Tensor):
        raise TypeError(f"Perch convolutional output must be a tensor, got {type(output).__name__}.")
    return output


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
        classification_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(dim=1).mean()
        l1_loss = self.classifier.l1_regularization()
        loss = self.loss_coefficients["classification"] * classification_loss + self.loss_coefficients["l1"] * l1_loss
        return loss, {
            "loss": loss.item(),
            "loss/classification": classification_loss.item(),
            "loss/l1": l1_loss.item(),
        }

    def similarity_for_prototype(self, x: Tensor, proto_idx: int, **kwargs: object) -> Tensor:
        r"""Returns the raw (pre-top-k) activation trace for one ProtoNote.

        The ProtoNote encoder's convolution spans the full frequency axis of the Perch feature
        map (see ``ConceptEncoder``), so a single ProtoNote's activation only varies over time --
        height is always 1. This makes the returned map directly compatible with the generic
        ``(batch, 1, height, width)`` attribution convention used elsewhere in CaBRNet:
        ``location=(0, t)`` addresses time index ``t`` within it, exactly like ``location=(h, w)``
        addresses a spatial position in an image-based model's similarity map.

        Args:
            x (Tensor): Input spectrogram batch.
            proto_idx (int): ProtoNote channel index in ``[0, num_features)``.

        Returns:
            Raw activation trace with shape ``(batch, 1, 1, T)``.

        Raises:
            IndexError: If ``proto_idx`` does not identify a ProtoNote channel.
        """
        convnet = self.extractor.convnet
        if not isinstance(convnet, nn.Module):
            raise TypeError("ProtoMelody extractor convnet must be a torch module.")
        add_on = self.extractor.add_on
        if not isinstance(add_on, nn.Module):
            raise TypeError("ProtoMelody extractor add_on must be a torch module.")
        encoder = add_on.sae
        if not isinstance(encoder, ConceptEncoder):
            raise TypeError("ProtoMelody extractor add_on must expose a ConceptEncoder 'sae' submodule.")

        if not 0 <= proto_idx < encoder.feature_dim:
            raise IndexError(f"ProtoNote index {proto_idx} is outside [0, {encoder.feature_dim}).")
        features = _unwrap_feature_map(convnet(x))
        dense = encoder.dense_codes(features)  # (B, feature_dim, T)
        return dense[:, proto_idx : proto_idx + 1].unsqueeze(2)  # (B, 1, 1, T)

    def epilogue(
        self,
        dataloaders: dict[str, DataLoader],
        optimizer_mngr: OptimizerManager,
        output_dir: Path,
        device: str | torch.device = "cuda:0",
        verbose: bool = False,
        num_projections: int = 3,
        **kwargs: object,
    ) -> list[dict]:
        r"""Records each ProtoNote's strongest projection-set clips and frames.

        Unlike ProtoPNet-style prototypes, ProtoNotes are shared across every class (the same
        500-note vocabulary feeds every melody), so there is no per-class membership to restrict
        comparison to: this tracks each note's strongest ``(img_idx, t)`` locations and raw
        activation scores over the whole projection set. Nothing about the model is modified --
        this is metadata for explanation/visualization only (see ``similarity_for_prototype``,
        which the same ``(0, t)`` locations address).

        Args:
            dataloaders (dict[str, DataLoader]): Must contain a "projection_set" loader.
            optimizer_mngr (OptimizerManager): Unused; kept for the generic epilogue signature.
            output_dir (Path): Unused; kept for the generic epilogue signature.
            device (str | torch.device, optional): Device used for projection. Default: "cuda:0".
            verbose (bool, optional): Whether to display progress. Default: False.
            num_projections (int, optional): Number of distinct clips retained per ProtoNote. Default: 3.

        Returns:
            Up to ``num_projections`` entries per ProtoNote, ordered by decreasing score.
        """
        del optimizer_mngr, output_dir, kwargs
        if num_projections < 1:
            raise ValueError("num_projections must be positive.")
        convnet = self.extractor.convnet
        if not isinstance(convnet, nn.Module):
            raise TypeError("ProtoMelody extractor convnet must be a torch module.")
        add_on = self.extractor.add_on
        if not isinstance(add_on, nn.Module):
            raise TypeError("ProtoMelody extractor add_on must be a torch module.")
        encoder = add_on.sae
        if not isinstance(encoder, ConceptEncoder):
            raise TypeError("ProtoMelody extractor add_on must expose a ConceptEncoder 'sae' submodule.")

        dataloader = dataloaders["projection_set"]
        dataloader_indices = get_dataloader_indices(dataloader)
        batch_size = 1 if dataloader.batch_size is None else dataloader.batch_size

        self.eval()
        self.to(device)
        num_notes = encoder.feature_dim
        best_score = torch.full((num_notes, num_projections), -float("inf"), device=device)
        best_img_idx = torch.full((num_notes, num_projections), -1, dtype=torch.long, device=device)
        best_t = torch.full((num_notes, num_projections), -1, dtype=torch.long, device=device)

        with torch.no_grad():
            for batch_idx, (inputs, _) in enumerate(
                tqdm(dataloader, desc="ProtoNote projection", disable=not verbose, leave=False)
            ):
                features = _unwrap_feature_map(convnet(inputs.to(device)))
                dense = encoder.dense_codes(features)  # (B, num_notes, T)
                scores, times = dense.max(dim=2)  # (B, num_notes)
                sample_positions = batch_idx * batch_size + torch.arange(len(scores))
                image_indices = torch.as_tensor(dataloader_indices[sample_positions], device=device)
                candidate_scores = torch.cat((best_score, scores.T), dim=1)
                candidate_times = torch.cat((best_t, times.T), dim=1)
                candidate_images = torch.cat((best_img_idx, image_indices.expand(num_notes, -1)), dim=1)
                best_score, selected = candidate_scores.topk(num_projections, dim=1)
                best_t = candidate_times.gather(1, selected)
                best_img_idx = candidate_images.gather(1, selected)

        return [
            {
                "proto_idx": proto_idx,
                "projection_rank": rank,
                "img_idx": int(best_img_idx[proto_idx, rank]),
                "t": int(best_t[proto_idx, rank]),
                "score": float(best_score[proto_idx, rank]),
            }
            for proto_idx in range(num_notes)
            for rank in range(num_projections)
            if int(best_img_idx[proto_idx, rank]) >= 0
        ]

    def sufficient_notes(self, class_idx: int, z: Tensor, budget: float) -> tuple[Tensor, float]:
        r"""Greedily finds a minimal sufficient set of notes certifying one class prediction.

        In ``MelodyHead.forward()``, the coefficient of ``z`` in the per-melody log-likelihood
        ratio is ``active_llr - inactive_llr = softplus(...) - logsigmoid(-note_logits)``, which
        is always non-negative (``softplus`` is always positive, ``logsigmoid`` always negative).
        Since the class logit is a ``logsumexp`` of affine, non-negative-coefficient functions of
        ``z``, it is exactly monotonic in every note: zeroing any subset of notes can only ever
        decrease it, and the worst case (maximum possible drop) is exactly zeroing every note
        outside the kept set -- no relaxation or search over completions is needed.

        This exploits that directly: starting from every note kept, it repeatedly zeroes
        whichever currently-kept note causes the smallest increase in the exact logit drop,
        stopping the moment the next removal would push the cumulative drop past ``budget``.

        Cost scales roughly quadratically in ``z.numel()`` (each of up to that many removal
        steps batch-evaluates all remaining candidates), so this is meant for explaining one
        note pattern at a time, not for training-time or batched use.

        Args:
            class_idx (int): Global class index to certify (must be one of this classifier's
                active classes).
            z (Tensor): Single note pattern with shape ``(N, T)``, values in ``[0, 1]``.
            budget (float): Maximum tolerated drop (in nats) in the target class's logit
                from removing notes.

        Returns:
            Boolean keep-mask with shape ``(N, T)`` (``True`` = note kept in the sufficient
            explanation), and the exact logit drop it incurs.
        """
        classifier = self.classifier
        active = classifier.active_class_indices
        matches = (active == class_idx).nonzero(as_tuple=True)[0]
        if matches.numel() != 1:
            raise ValueError(f"class_idx={class_idx} must be exactly one active class, found {matches.numel()}")
        active_position = int(matches.item())
        K = classifier.num_melody_per_class
        start, stop = active_position * K, (active_position + 1) * K

        N, T = z.shape
        T_p = classifier.t_proto
        with torch.no_grad():
            note_logits = classifier.prototype_logits()[start:stop]  # (K, N, T_p)
            log_p = F.logsigmoid(note_logits)
            log_1mp = F.logsigmoid(-note_logits)
            log_b = F.logsigmoid(classifier.baseline_logits)[None, :, None]
            log_1mb = F.logsigmoid(-classifier.baseline_logits)[None, :, None]
            weight = F.softplus(log_p - log_b + log_1mb) - log_1mp  # (K, N, T_p), always >= 0
            const = log_1mp.sum(dim=(1, 2))  # (K,)
            log_beta = F.log_softmax(classifier.beta_logits, dim=-1)[active_position]  # (K,)

            def class_logit(z_batch: Tensor) -> Tensor:
                """z_batch: (B, N, T) -> unnormalized class logit (B,)."""
                s = F.conv1d(z_batch, weight, padding=T_p - 1)  # (B, K, T_padded)
                return torch.logsumexp(s + const[None, :, None] + log_beta[None, :, None], dim=(1, 2))

            full_logit = class_logit(z.unsqueeze(0)).squeeze(0)
            # A zero-valued note contributes nothing to class_logit regardless of keep_mask (z *
            # keep_mask is 0 either way), so removing one always costs exactly 0 drop -- the
            # greedy loop below would strip every such note first regardless, since "0 drop" is
            # always at least as good as any other candidate. Seeding keep_mask from z > 0 skips
            # that guaranteed-first phase; the result is identical, just far cheaper for a sparse
            # z (e.g. top-k sparse notes: only k*T of the N*T cells are ever candidates at all).
            keep_mask = z > 0
            current_logit = full_logit

            while True:
                candidates_idx = keep_mask.nonzero(as_tuple=False)  # (num_candidates, 2)
                if candidates_idx.shape[0] == 0:
                    break
                base = z * keep_mask
                z_batch = base.unsqueeze(0).repeat(candidates_idx.shape[0], 1, 1)
                z_batch[torch.arange(candidates_idx.shape[0]), candidates_idx[:, 0], candidates_idx[:, 1]] = 0.0
                logits = class_logit(z_batch)  # (num_candidates,)
                best = int(logits.argmax().item())
                tentative_drop = (full_logit - logits[best]).item()
                if tentative_drop > budget:
                    break
                pos = candidates_idx[best]
                keep_mask[pos[0], pos[1]] = False
                current_logit = logits[best]

        return keep_mask, float((full_logit - current_logit).item())

    def evaluate(
        self,
        dataloaders: dict[str, DataLoader],
        dataset_name: str = "test_set",
        device: str = "cuda:0",
        tqdm_position: int = 0,
        verbose: bool = False,
        **kwargs: object,
    ) -> dict[str, float]:
        """Evaluates one BirdSet split with AudioProtoPNet-compatible multilabel metrics.

        Args:
            dataloaders (dict[str, DataLoader]): Mapping of evaluation dataloaders.
            dataset_name (str, optional): Name of the BirdSet split. Default: "test_set".
            device (str, optional): Device used for evaluation. Default: "cuda:0".
            tqdm_position (int, optional): Position of the progress bar. Default: 0.
            verbose (bool, optional): Whether to display evaluation progress. Default: False.
            **kwargs: Additional batch-evaluation options.

        Returns:
            Evaluation statistics prefixed by the dataset name.
        """
        dataloader = dataloaders[dataset_name]
        if not isinstance(dataloader.dataset, BirdSetSpectroDataset):
            raise TypeError(
                f"ProtoMelody evaluation requires BirdSetSpectroDataset, got {type(dataloader.dataset).__name__}."
            )
        class_indices = torch.tensor(
            BirdSetSpectroDataset.get_declared_class_indices(dataloader.dataset.subset), dtype=torch.long
        )
        if class_indices.numel() == 0:
            raise ValueError(f"BirdSet subset {dataloader.dataset.subset!r} declares no classes.")
        result = self._evaluate_batches(
            dataloader=dataloader,
            device=device,
            tqdm_position=tqdm_position,
            verbose=verbose,
            collect_predictions=True,
            **kwargs,
        )
        stats = {f"{dataset_name}/{key}": value for key, value in result.stats.items()}
        if result.logits is None or result.labels is None:
            return stats
        logits, labels = result.logits, result.labels
        if labels.ndim != 2 or logits.shape[1] != labels.shape[1]:
            raise ValueError("ProtoMelody requires logits and multi-label targets with matching class dimensions.")
        if class_indices[-1] >= logits.shape[1]:
            raise ValueError(
                f"BirdSet class index {class_indices[-1].item()} exceeds model outputs ({logits.shape[1]})."
            )
        logits, labels = logits.index_select(1, class_indices), labels.index_select(1, class_indices)
        targets = labels >= 0.5
        valid_samples = targets.any(dim=1)
        if valid_samples.any():
            predictions = logits[valid_samples].argmax(dim=1)
            stats[f"{dataset_name}/acc/top1"] = float(
                targets[valid_samples].gather(1, predictions.unsqueeze(1)).float().mean()
            )
        valid_classes = (targets.sum(dim=0) > 0) & (targets.sum(dim=0) < targets.shape[0])
        if valid_classes.any():
            scores = logits[:, valid_classes].sigmoid().numpy()
            targets_numpy = targets[:, valid_classes].numpy()
            stats[f"{dataset_name}/auroc/macro"] = float(roc_auc_score(targets_numpy, scores, average="macro"))
            stats[f"{dataset_name}/cmap"] = float(average_precision_score(targets_numpy, scores, average="macro"))
        else:
            logger.warning("AUROC and cMAP are undefined: no class has both positive and negative examples.")
        return stats
