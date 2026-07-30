"""AudioProtoPNet architecture and evaluation

Note that it does not match 100% the implementation of audioprotopnet,
in particular the epsilon approximation to compute the similarity. See here:
    https://huggingface.co/DBD-research-group/AudioProtoPNet-5-BirdSet-XCL/blob/main/modeling_protonet.py
"""

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from loguru import logger
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from cabrnet.archs.generic.model import CaBRNet, _prototype_membership
from cabrnet.archs.protopnet.model import ProtoPNet
from cabrnet.core.utils.data import get_dataloader_indices
from cabrnet.core.utils.optimizers import OptimizerManager
from cabrnet.core.visualization.depictor import ProtoDepictor
from cabrnet.core.visualization.explainer import ExplanationGraph
from cabrnet.datasets.birdset import BirdSetSpectroDataset

from .decision import AudioProtoPNetClassifier
from .loading import is_protoaudio_state_dict, load_protoaudio_state_dict


class AudioProtoPNet(ProtoPNet):
    r"""AudioProtoPNet's cosine-similarity, pooling, and evaluation behavior.

    Attributes:
        extractor: Same as ProtoPNet.
        classifier: Same as ProtoPNet, using AudioProtoPNetClassifier.
    """

    classifier: AudioProtoPNetClassifier

    def __init__(self, extractor: nn.Module, classifier: AudioProtoPNetClassifier, **kwargs) -> None:
        r"""Same as ProtoPNet.

        Args:
            extractor (Module): Same as ProtoPNet.
            classifier (AudioProtoPNetClassifier): Same as ProtoPNet.
            **kwargs: Same as CaBRNet.
        """
        if not isinstance(classifier, AudioProtoPNetClassifier):
            raise TypeError(f"AudioProtoPNet only supports AudioProtoPNetClassifier, got {type(classifier).__name__}")
        CaBRNet.__init__(self, extractor, classifier, **kwargs)

    def load_state_dict(self, state_dict: dict[str, Any], **kwargs) -> None:
        r"""Load either a published ProtoAudio checkpoint or a regular state dict.

        Args:
            state_dict (dict[str, Any]): State dictionary to load.
            **kwargs: Options forwarded to the parent implementation.
        """
        if is_protoaudio_state_dict(state_dict):
            load_protoaudio_state_dict(self, state_dict)
            return
        state_dict = state_dict.copy()
        state_dict.pop("classifier.proto_class_map", None)
        nn.Module.load_state_dict(self, state_dict, **kwargs)

    def forward(self, inputs: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Return class logits and prototype distances for ``inputs``.

        Args:
            inputs (Tensor): Preprocessed spectrogram batch.
            **kwargs: Additional extractor options.

        Returns:
            Class logits and prototype distances.
        """
        features = self.extractor(inputs, **kwargs)
        similarities = self.classifier.similarity_layer.similarities(features, self.classifier.prototypes)
        max_similarities = similarities.flatten(start_dim=2).amax(dim=2)
        return self.classifier.last_layer(max_similarities), 1 - max_similarities

    def loss(self, model_output: Any, label: torch.Tensor, **kwargs) -> tuple[torch.Tensor, dict[str, float]]:
        r"""Compute BCE evaluation loss, not the original asymmetric training loss.

        Args:
            model_output (Any): Model logits and prototype distances.
            label (Tensor): Multi-label target tensor.

        Returns:
            BCE loss and its scalar statistics.
            **kwargs: Unused compatibility options.
        """
        logits = model_output[0]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, label.to(dtype=logits.dtype))
        return loss, {"loss": loss.item()}

    def epilogue(
        self,
        dataloaders: dict[str, DataLoader],
        optimizer_mngr: OptimizerManager,
        output_dir: Path,
        device: str | torch.device = "cuda:0",
        verbose: bool = False,
        **kwargs,
    ) -> list[dict]:
        r"""Record each published prototype's strongest projection patch.

        Published AudioProtoPNet weights are already projected. Unlike ProtoPNet's
        training epilogue, this only writes projection metadata and never updates
        prototypes or performs class-constrained pruning/fine-tuning.

        Args:
            dataloaders (dict[str, DataLoader]): Dataloaders containing the projection set.
            optimizer_mngr (OptimizerManager): Unused optimizer manager.
            output_dir (Path): Unused checkpoint directory.
            device (str | torch.device, optional): Device used for projection. Default: cuda:0.
            verbose (bool, optional): Whether to display projection progress. Default: False.

        Returns:
            Projection information for every prototype.
            **kwargs: Unused compatibility options.
        """
        del optimizer_mngr, output_dir, kwargs
        return self.project(
            dataloader=dataloaders["projection_set"],
            device=device,
            verbose=verbose,
            update_prototypes=False,
        )

    def project(
        self,
        dataloader: DataLoader,
        device: str | torch.device = "cuda:0",
        verbose: bool = False,
        tqdm_position: int = 0,
        update_prototypes: bool = True,
        duplicate_strategy: str = "IGNORE",
    ) -> list[dict]:
        r"""Project using positive multi-label membership without full-class convolution.

        Only the prototypes associated with labels present in the current batch
        are compared. This is equivalent to generic class-constrained projection,
        but avoids computing similarities against all XCL prototypes.

        Args:
            dataloader (DataLoader): Projection dataloader.
            device (str | torch.device, optional): Device used for projection. Default: cuda:0.
            verbose (bool, optional): Whether to display projection progress. Default: False.
            tqdm_position (int, optional): Position of the progress bar. Default: 0.
            update_prototypes (bool, optional): Whether to replace prototype vectors. Default: True.
            duplicate_strategy (str, optional): Duplicate-projection policy. Default: IGNORE.

        Returns:
            Projection information for every prototype.
        """
        if duplicate_strategy != "IGNORE":
            raise ValueError("AudioProtoPNet projection only supports duplicate_strategy='IGNORE'.")

        self.eval()
        self.to(device)
        proto_class_map = self.classifier.prototype_class_mapping
        projection_info = {
            proto_idx: {"img_idx": -1, "h": -1, "w": -1, "score": -float("inf")}
            for proto_idx in range(self.num_prototypes)
        }
        projection_vectors = self.classifier.prototypes.clone() if update_prototypes else None
        dataloader_indices = None
        batch_size = 1 if dataloader.batch_size is None else dataloader.batch_size

        with torch.no_grad():
            for batch_idx, (inputs, labels) in tqdm(
                enumerate(dataloader),
                desc="Prototype projection",
                total=len(dataloader),
                leave=False,
                position=tqdm_position,
                disable=not verbose,
            ):
                if dataloader_indices is None:
                    dataloader_indices = get_dataloader_indices(dataloader)
                features = self.features(inputs.to(device))
                memberships = _prototype_membership(labels, self.classifier.num_classes, proto_class_map)
                prototype_indices = torch.where(memberships.any(dim=0))[0].to(features.device)
                if prototype_indices.numel() == 0:
                    continue

                similarities = self.classifier.similarity_layer.similarities(
                    features, self.classifier.prototypes[prototype_indices]
                )
                scores, locations = similarities.flatten(start_dim=2).max(dim=2)
                local_indices = torch.full((self.num_prototypes,), -1, dtype=torch.long, device=features.device)
                local_indices[prototype_indices] = torch.arange(len(prototype_indices), device=features.device)
                width = features.shape[-1]

                for image_idx in range(len(labels)):
                    for prototype_idx in torch.where(memberships[image_idx])[0].tolist():
                        local_idx = int(local_indices[prototype_idx])
                        score = scores[image_idx, local_idx]
                        if score <= projection_info[prototype_idx]["score"]:
                            continue
                        h, w = divmod(int(locations[image_idx, local_idx]), width)
                        sample_position = batch_idx * batch_size + image_idx
                        assert dataloader_indices is not None
                        projection_info[prototype_idx] = {
                            "img_idx": int(dataloader_indices[sample_position]),
                            "h": h,
                            "w": w,
                            "score": score.item(),
                        }
                        if projection_vectors is not None:
                            projection_vectors[prototype_idx] = features[image_idx, :, h : h + 1, w : w + 1].cpu()

        if projection_vectors is not None:
            self.classifier.prototypes.copy_(projection_vectors)
        return [projection_info[proto_idx] | {"proto_idx": proto_idx} for proto_idx in projection_info]

    def evaluate(
        self,
        dataloaders: dict[str, DataLoader],
        dataset_name: str = "test_set",
        device: str | torch.device = "cuda:0",
        tqdm_position: int = 0,
        verbose: bool = False,
        **kwargs,
    ) -> dict[str, float]:
        r"""Evaluate one BirdSet split using multi-label metrics.

        Args:
            dataloaders (dict[str, DataLoader]): Mapping of evaluation dataloaders.
            dataset_name (str, optional): Name of the BirdSet split to evaluate. Default: test_set.
            device (str | torch.device, optional): Device used for evaluation. Default: cuda:0.
            tqdm_position (int, optional): Position of the progress bar. Default: 0.
            verbose (bool, optional): Whether to display evaluation progress. Default: False.

        Returns:
            Evaluation statistics prefixed by dataset name.
            **kwargs: Additional batch-evaluation options.
        """
        dataloader = dataloaders[dataset_name]
        if not isinstance(dataloader.dataset, BirdSetSpectroDataset):
            raise TypeError(
                f"AudioProtoPNet evaluation requires BirdSetSpectroDataset, got {type(dataloader.dataset).__name__}."
            )
        class_indices = torch.tensor(
            BirdSetSpectroDataset.get_declared_class_indices(dataloader.dataset.subset), dtype=torch.long
        )
        if class_indices.numel() == 0:
            raise ValueError(f"BirdSet subset {dataloader.dataset.subset!r} declares no classes.")
        if class_indices[-1] >= self.classifier.num_classes:
            raise ValueError(
                f"BirdSet class index {class_indices[-1].item()} exceeds model outputs ({self.classifier.num_classes})."
            )
        result = self._evaluate_batches(
            dataloader=dataloader,
            device=device,
            tqdm_position=tqdm_position,
            verbose=verbose,
            collect_predictions=True,
            prediction_indices=class_indices,
            **kwargs,
        )
        stats = {f"{dataset_name}/{key}": value for key, value in result.stats.items()}
        if result.logits is None or result.labels is None:
            return stats
        logits, labels = result.logits, result.labels
        if labels.ndim != 2 or logits.shape[1] != labels.shape[1]:
            raise ValueError("AudioProtoPNet requires logits and multi-label targets with matching class dimensions.")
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

    def explain(
        self,
        img: torch.Tensor,
        preprocess: Callable | None,
        depictor: ProtoDepictor,
        prototype_dir: Path = Path.cwd(),
        output_dir: Path = Path.cwd(),
        output_format: str = "pdf",
        device: str | torch.device = "cuda:0",
        exist_ok: bool = False,
        disable_rendering: bool = False,
        num_closest: int = 10,
        class_specific: bool = True,
        target: int | None = None,
        **kwargs,
    ) -> list[tuple[int, float, bool]]:
        r"""Explain one selected AudioProtoPNet output class.

        Args:
            img (Tensor): Complex STFT of the selected sample.
            preprocess (Callable | None): Dataset preprocessing transform.
            depictor (ProtoDepictor): Spectrogram depictor used to render prototype evidence.
            prototype_dir (Path, optional): Directory containing prototype depictions. Default: current directory.
            output_dir (Path, optional): Destination directory for the explanation. Default: current directory.
            output_format (str, optional): Explanation graph file format. Default: pdf.
            device (str | torch.device, optional): Device used for inference and depiction. Default: cuda:0.
            exist_ok (bool, optional): Whether existing output files may be reused. Default: False.
            disable_rendering (bool, optional): Whether to return prototype scores without files. Default: False.
            num_closest (int, optional): Maximum number of prototypes to include. Default: 10.
            class_specific (bool, optional): Unused compatibility option. Default: True.
            target (int | None, optional): Required output class to explain. Default: None.

        Returns:
            Selected prototype indices, scores, and similarity flags.
            **kwargs: Unused compatibility options.
        """
        del class_specific, kwargs
        if not isinstance(img, torch.Tensor):
            raise TypeError("AudioProtoPNet explanations require a complex STFT tensor from the dataset.")
        if target is None:
            raise ValueError("AudioProtoPNet explanations require an explicit target class.")
        if not 0 <= target < self.classifier.num_classes:
            raise ValueError(f"Target class must be in [0, {self.classifier.num_classes}), got {target}.")
        if preprocess is None:
            raise ValueError("AudioProtoPNet explanations require the dataset preprocessing transform.")

        self.eval()
        model_input = preprocess(img)
        if not isinstance(model_input, torch.Tensor):
            raise TypeError("AudioProtoPNet preprocessing must return a tensor.")
        if model_input.ndim == 3:
            model_input = model_input.unsqueeze(0)
        if model_input.ndim != 4:
            raise ValueError(f"Expected preprocessed audio shaped (N, C, F, T), got {tuple(model_input.shape)}.")

        self.to(device)
        prototype_class_map = self.classifier.prototype_class_mapping
        prototype_indices = [
            int(prototype_idx)
            for prototype_idx in np.flatnonzero(prototype_class_map[:, target])
            if self.classifier.prototype_is_active(int(prototype_idx))
        ]
        if not prototype_indices:
            raise ValueError(f"Target class {target} has no active prototypes.")
        prototype_indices_tensor = torch.tensor(prototype_indices, device=device)
        with torch.no_grad():
            features = self.features(model_input.to(device))
            similarities = self.classifier.similarity_layer.similarities(
                features, self.classifier.prototypes[prototype_indices_tensor]
            )
        distances = 1 - similarities.flatten(start_dim=2).amax(dim=2)[0]

        explanation = ExplanationGraph(output_dir=output_dir)
        if not disable_rendering:
            spectro_to_img = getattr(depictor, "spectro_to_img", None)
            if spectro_to_img is None:
                raise TypeError("AudioProtoPNet explanations require a spectrogram depictor.")
            spectrogram = spectro_to_img(img.unsqueeze(0)).squeeze(0).detach().cpu().numpy()
            minimum, maximum = spectrogram.min(), spectrogram.max()
            normalized = (
                (spectrogram - minimum) / (maximum - minimum) if maximum > minimum else np.zeros_like(spectrogram)
            )
            original_path = output_dir / "original.png"
            output_dir.mkdir(parents=True, exist_ok=exist_ok)
            Image.fromarray((np.flip(normalized, axis=0) * 255).astype(np.uint8), mode="L").save(original_path)
            (output_dir / "test_patches").mkdir(parents=True, exist_ok=exist_ok)
            explanation.set_test_image(img_path=original_path)

        most_relevant_prototypes = []
        for _ in range(num_closest):
            prototype_position = int(torch.argmin(distances).item())
            prototype_idx = prototype_indices[prototype_position]
            distance = distances[prototype_position]
            if distance == float("inf"):
                break
            score = self.classifier.similarity_layer.distances_to_similarities(distance).item()
            most_relevant_prototypes.append((prototype_idx, score, True))
            if not disable_rendering:
                patch_path = depictor.save(
                    raw_input=img,
                    folder=output_dir / "test_patches",
                    filename=f"proto_similarity_{prototype_idx}",
                    proto_idx=prototype_idx,
                    device=device,
                    location="max",
                )
                explanation.add_similarity(
                    prototype_img_path=prototype_dir / f"prototype_{prototype_idx}.png",
                    test_patch_img_path=patch_path,
                    label=f"Prototype {prototype_idx}\n(class {target}, score: {score:.2f})",
                )
            distances[prototype_position] = float("inf")

        if not disable_rendering:
            explanation.add_prediction(target)
            explanation.render(output_format=output_format)
        return most_relevant_prototypes

    def explain_global(
        self,
        prototype_dir: Path,
        output_dir: Path,
        output_format: str = "pdf",
        **kwargs,
    ) -> None:
        r"""Reject global graphs, which are not meaningful for the XCL classifier.

        Args:
            prototype_dir (Path): Directory containing prototype depictions.
            output_dir (Path): Destination directory for graph files.
            output_format (str, optional): Requested graph file format. Default: pdf.
            **kwargs: Unused compatibility options.
        """
        del prototype_dir, output_dir, output_format, kwargs
        raise NotImplementedError(
            "AudioProtoPNet does not support a global Graphviz explanation: "
            "the 9,736-class graph is not a useful representation."
        )

    def check_analysis_support(self, analysis: str) -> None:
        r"""Reject analysis modes that require image-space perturbations or masks.

        Args:
            analysis (str): Analysis mode to validate.
        """
        if analysis in {"perturbation", "pointing_game"}:
            raise NotImplementedError(f"AudioProtoPNet does not support {analysis.replace('_', ' ')} analysis.")
