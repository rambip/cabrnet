"""Train vs. test comparison of ProtoMelody heads, with Perch v2 as a head-to-head baseline.

All models see the same clean (no pink noise) clips in a single pass over each subset.
Metrics are those of ``ProtoMelody.evaluate`` (top-1 on labelled clips, macro AUROC, cmAP),
restricted to the subset's declared classes (BirdSetSpectroDataset.get_declared_class_indices).

Usage (from the repository root):
    python experiments/protomelody/evaluate_pilot.py \
        --model labels=result/pilot/head_labels/final --model distill=result/pilot/head_distill/final \
        --subsets hsn_train uhh_train hsn_test uhh_test --output result/pilot/eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor
from tqdm import tqdm

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.archs.protomelody.distill import perch_indices_for_xcl
from cabrnet.archs.protomelody.perch_v2 import PerchModel
from cabrnet.core.utils.parser import load_config
from cabrnet.datasets.birdset import BirdSetSpectroDataset

sys.path.insert(0, str(Path(__file__).parent))
from time_augmentation import melody_transform  # noqa: E402


def load_head(checkpoint_dir: Path, device: str) -> CaBRNet:
    """Loads a trained head as a plain ProtoMelody (no distillation teacher)."""
    config = load_config(checkpoint_dir / "model_arch.yml")
    config["top_arch"] = {"module": "cabrnet.archs.protomelody.model", "name": "ProtoMelody"}
    model = CaBRNet.build_from_config(config, state_dict_path=checkpoint_dir / "model_state.pth")
    return model.eval().to(device)


def metrics(logits: Tensor, labels: Tensor) -> dict[str, float]:
    """Same metrics as ProtoMelody.evaluate, on already class-restricted logits and labels."""
    targets = labels >= 0.5
    out: dict[str, float] = {"n_clips": float(len(labels)), "n_labelled": float(targets.any(1).sum())}
    valid_samples = targets.any(dim=1)
    if valid_samples.any():
        predictions = logits[valid_samples].argmax(dim=1)
        out["acc/top1"] = float(targets[valid_samples].gather(1, predictions.unsqueeze(1)).float().mean())
    valid_classes = (targets.sum(dim=0) > 0) & (targets.sum(dim=0) < targets.shape[0])
    if valid_classes.any():
        scores = logits[:, valid_classes].sigmoid().numpy()
        y = targets[:, valid_classes].numpy()
        out["auroc/macro"] = float(roc_auc_score(y, scores, average="macro"))
        out["cmap"] = float(average_precision_score(y, scores, average="macro"))
        out["n_classes"] = float(valid_classes.sum())
    return out


def distillation_stats(student: dict[str, Tensor], teacher: Tensor) -> dict[str, float]:
    """Mean per-clip BCE of each student against sigmoid(teacher), and its floor (target entropy).

    Both are summed over the active classes, as in ProtoMelodyPerchDistill.loss.
    """
    target = teacher.sigmoid()
    floor = torch.nn.functional.binary_cross_entropy(target, target, reduction="none").sum(1).mean()
    out = {"distill_floor": float(floor)}
    for name, logits in student.items():
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(1).mean()
        out[f"distill_bce/{name}"] = float(bce)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", default=[], metavar="NAME=CHECKPOINT_DIR")
    parser.add_argument("--no-perch", action="store_true", help="skip the Perch v2 baseline")
    parser.add_argument("--perch-weights", type=Path, default=Path("trained_models/perch_v2.pth"))
    parser.add_argument(
        "--perch-ebird-classes", type=Path,
        default=Path("trained_models/perch_v2_assets/assets/perch_v2_ebird_classes.csv"),
    )
    parser.add_argument("--root", type=Path, default=Path("data/BirdSet"))
    parser.add_argument("--subsets", nargs="+", default=["hsn_train", "uhh_train", "hsn_test", "uhh_test"])
    parser.add_argument("--max-clips", type=int, default=None, help="random cap per subset (seed 0)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    heads = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        heads[name] = load_head(Path(path), args.device)
    active = next(iter(heads.values())).classifier.active_class_indices.cpu() if heads else None
    perch = None
    if not args.no_perch:
        perch = PerchModel()
        perch.load_state_dict(torch.load(args.perch_weights, map_location="cpu", weights_only=True))
        perch = perch.eval().to(args.device)

    results: dict[str, dict[str, dict[str, float]]] = {}
    for subset in args.subsets:
        dataset = BirdSetSpectroDataset(
            args.root, subset, transform=melody_transform(augment=False),
            n_fft=1024, win_length=640, center=False, hop_time=0.01, width=500,
        )
        if args.max_clips is not None and len(dataset) > args.max_clips:
            indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[: args.max_clips]
            dataset = torch.utils.data.Subset(dataset, indices.tolist())
        classes = torch.tensor(BirdSetSpectroDataset.get_declared_class_indices(subset), dtype=torch.long)
        perch_classes = perch_indices_for_xcl(classes, args.perch_ebird_classes).to(args.device)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True
        )
        logits: dict[str, list[Tensor]] = {name: [] for name in [*heads, *(["perch_v2"] if perch else [])]}
        active_logits: dict[str, list[Tensor]] = {name: [] for name in [*heads, *(["perch_v2"] if perch else [])]}
        perch_active = (
            perch_indices_for_xcl(active, args.perch_ebird_classes).to(args.device)
            if perch is not None and active is not None else None
        )
        labels: list[Tensor] = []
        with torch.inference_mode():
            for x, y in tqdm(loader, desc=subset, mininterval=30):
                x = x.to(args.device, non_blocking=True)
                for name, head in heads.items():
                    out = head(x).logits
                    logits[name].append(out.index_select(1, classes.to(args.device)).float().cpu())
                    active_logits[name].append(out.index_select(1, active.to(args.device)).float().cpu())
                if perch is not None:
                    out = perch(x)
                    logits["perch_v2"].append(out.index_select(1, perch_classes).float().cpu())
                    if perch_active is not None:
                        active_logits["perch_v2"].append(out.index_select(1, perch_active).float().cpu())
                labels.append(y.index_select(1, classes))
        y_all = torch.cat(labels)
        results[subset] = {name: metrics(torch.cat(chunks), y_all) for name, chunks in logits.items()}
        if perch_active is not None:
            teacher = torch.cat(active_logits["perch_v2"])
            students = {name: torch.cat(active_logits[name]) for name in heads}
            results[subset]["distillation"] = distillation_stats(students, teacher)
        for name, stats in results[subset].items():
            print(json.dumps({"subset": subset, "model": name, **stats}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
