import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from utils import (build_model, load_best_checkpoint, load_model_spec,
                   load_pretrained_weights, make_run_id, parameter_count,
                   save_checkpoint)


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_model_specs_and_224_outputs(self):
        for name in ("resnet", "deit", "vim"):
            with self.subTest(name=name):
                kwargs, expected, size = load_model_spec(name)
                self.assertEqual(size, 224)
                model = build_model(name, kwargs).eval()
                self.assertEqual(parameter_count(model), expected)
                logits = model(torch.randn(1, 3, 224, 224))
                self.assertEqual(logits.shape, (1, 30))
                logits.square().mean().backward()
                self.assertTrue(all(parameter.grad is not None and
                                    torch.isfinite(parameter.grad).all()
                                    for parameter in model.parameters()))

    def test_backbone_pretraining_requires_exact_keys(self):
        model = build_model("resnet", {"num_classes": 30})
        state = build_model("resnet", {"num_classes": 1000}).state_dict()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "official.pt"
            torch.save(state, path)
            with patch("utils._download_pretrained", return_value=path):
                load_pretrained_weights("resnet", model)
                missing_head = {key: value for key, value in state.items()
                                if key not in {"fc.weight", "fc.bias"}}
                torch.save(missing_head, path)
                with self.assertRaisesRegex(RuntimeError, "ImageNet-1K head"):
                    load_pretrained_weights("resnet", model)
                state.pop("layer1.0.conv1.weight")
                torch.save(state, path)
                with self.assertRaisesRegex(RuntimeError, "backbone mismatch"):
                    load_pretrained_weights("resnet", model)

    def test_best_checkpoint_roundtrip(self):
        kwargs = {"num_classes": 30}
        model = build_model("resnet", kwargs)
        resolved = {"model": "resnet", "seed": 42,
                    "model_kwargs": kwargs, "parameter_count": parameter_count(model)}
        run_id = make_run_id(resolved)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "best.pt"
            save_checkpoint(path, {"resolved": resolved, "run_id": run_id,
                                   "model_state_dict": model.state_dict()})
            restored, _, _ = load_best_checkpoint(path, "cpu")
            for key, value in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], value)


if __name__ == "__main__":
    unittest.main()
