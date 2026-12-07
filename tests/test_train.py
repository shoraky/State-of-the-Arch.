import unittest
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from train import learning_rate, make_transforms, run_epoch, validate_config


class TrainTest(unittest.TestCase):
    def test_shared_config_and_schedule(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] /
                                 "configs/train.yaml").read_text())
        validate_config(config)
        self.assertEqual(config["data"]["image_size"], 224)
        self.assertEqual(config["training"]["epochs"], 30)
        schedule = dict(config["training"], epochs=4, warmup_epochs=1,
                        learning_rate=0.1, min_learning_rate=0.01)
        self.assertAlmostEqual(learning_rate(schedule, 0), 0.1)
        self.assertAlmostEqual(learning_rate(schedule, 3), 0.01)
        with self.assertRaisesRegex(ValueError, "precision"):
            validate_config({**config, "training": {**config["training"],
                                                      "precision": "bf16"}})

    def test_train_transform_and_epoch(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] /
                                 "configs/train.yaml").read_text())
        train_transform, eval_transform = make_transforms(config["data"], 224)
        self.assertEqual(train_transform.transforms[0].size, (224, 224))
        self.assertEqual(eval_transform.transforms[1].size, (224, 224))
        model = torch.nn.Linear(4, 3)
        loader = DataLoader(TensorDataset(torch.randn(7, 4),
                                          torch.randint(0, 3, (7,))), batch_size=3)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler_class = getattr(torch.amp, "GradScaler", None)
        scaler = (scaler_class("cuda", enabled=False) if scaler_class is not None
                  else torch.cuda.amp.GradScaler(enabled=False))
        metrics = run_epoch(model, loader, torch.device("cpu"), "fp32",
                            optimizer, scaler, accumulation_steps=2)
        self.assertEqual(metrics["samples"], 7)
        self.assertGreater(metrics["loss"], 0)


if __name__ == "__main__":
    unittest.main()
