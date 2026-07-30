"""Unit tests for named dataset collections (multiple test/validation sets)."""

import os
import unittest
from pathlib import Path

import torch

from cabrnet.archs.generic.model import CaBRNet
from cabrnet.core.utils.data import DatasetManager


class TestMultiDatasetCollections(unittest.TestCase):
    """Tests that named test/validation-set collections work end to end with a freshly built model."""

    def setUp(self) -> None:
        """Loads dataloaders for a config with two named validation sets, plus a freshly built ProtoPNet model."""
        config_dir = Path(os.path.dirname(os.path.realpath(__file__))) / "configs"
        self.dataset_config = config_dir / "dataset_multi_val.yml"
        self.datasets, self.selected_indices = DatasetManager.get_datasets_and_indices(config=self.dataset_config)
        self.dataloaders = DatasetManager.get_dataloaders(config=self.dataset_config)
        self.model = CaBRNet.build_from_config(config=config_dir / "model_arch_multi_val.yml")
        self.model.eval()

    def test_declares_two_named_validation_sets(self) -> None:
        """Flattens 'val_sets' into two distinct, correctly-prefixed dataloader names."""
        self.assertEqual(
            sorted(DatasetManager.val_set_names(self.dataloaders)), ["val_sets/slice_a", "val_sets/slice_b"]
        )

    def test_exposes_all_named_dataset_configurations(self) -> None:
        """Uses the shared manager view for both ordinary and named collection entries."""
        configurations = DatasetManager.get_dataset_configs(self.dataset_config)
        self.assertEqual(sorted(configurations), ["test_set", "val_sets/slice_a", "val_sets/slice_b"])

    def test_declares_one_legacy_test_set(self) -> None:
        """Keeps the legacy single 'test_set' unaffected by the 'val_sets' collection."""
        self.assertEqual(DatasetManager.test_set_names(self.dataloaders), ["test_set"])

    def test_partition_dataloader_yields_selected_source_samples(self) -> None:
        """Yields samples at the configured source-dataset indices."""
        for name, datasets in self.datasets.items():
            loader = self.dataloaders[name]
            indices = self.selected_indices[name]

            inputs, labels = next(iter(loader))
            expected_samples = [datasets["dataset"][int(index)] for index in indices[: len(inputs)]]
            expected_inputs, expected_labels = zip(*expected_samples)

            self.assertTrue(torch.equal(inputs, torch.stack(expected_inputs)))
            self.assertTrue(torch.equal(labels, torch.tensor(expected_labels)))

    def test_evaluates_each_named_validation_set(self) -> None:
        """Runs a full evaluation pass on each named validation set with an untrained model."""
        for val_set_name in DatasetManager.val_set_names(self.dataloaders):
            stats = self.model.evaluate(dataloaders=self.dataloaders, dataset_name=val_set_name, device="cpu")
            self.assertIn(f"{val_set_name}/loss", stats)
            self.assertIn(f"{val_set_name}/accuracy", stats)

    def test_collects_only_requested_prediction_columns(self) -> None:
        """Retains requested output columns without retaining the full classifier output."""
        result = self.model._evaluate_batches(
            dataloader=self.dataloaders["test_set"],
            device="cpu",
            collect_predictions=True,
            prediction_indices=torch.tensor([1]),
        )
        self.assertIsNotNone(result.logits)
        self.assertIsNotNone(result.labels)
        assert result.logits is not None and result.labels is not None
        self.assertEqual(result.logits.shape[1], 1)
        self.assertEqual(result.labels.ndim, 1)


if __name__ == "__main__":
    unittest.main()
