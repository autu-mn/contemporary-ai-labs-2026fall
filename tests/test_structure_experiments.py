"""Architecture experiment checks; no dataset download required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import structure_experiments as experiments


class StructureExperimentTests(unittest.TestCase):
    def test_models_and_gradcam_layers(self):
        expected = {"S0": 288746, "A1": 299530, "A2": 291672, "S1": 11173962}
        x = torch.randn(2, 3, 32, 32)
        for name, count in expected.items():
            net = experiments.model(name)
            self.assertEqual(net(x).shape, (2, 10))
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)
            self.assertIsInstance(net.gradcam_layer, torch.nn.Conv2d)

    def test_merged_split_keeps_training_indices(self):
        original = {
            "train": list(range(45000)),
            "val": list(range(45000, 47500)),
            "cal": list(range(47500, 50000)),
        }
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "outputs"
            output.mkdir(parents=True)
            (output / "split.json").write_text(json.dumps(original), encoding="utf-8")
            with patch.object(experiments, "OUT", output):
                experiments.prepare()
            merged = json.loads((output / "split_structure.json").read_text(encoding="utf-8"))
            self.assertEqual(merged["train"], original["train"])
            self.assertEqual(merged["val"], original["val"] + original["cal"])
            self.assertTrue(set(merged["train"]).isdisjoint(merged["val"]))


if __name__ == "__main__":
    unittest.main()
