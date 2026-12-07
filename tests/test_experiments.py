import argparse
import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from PIL import Image

from train import train_one
from utils import interpolate_positions, make_run_id


class ExperimentTest(unittest.TestCase):
    def test_position_interpolation_preserves_cls_and_grid(self):
        for middle in (False, True):
            pos = torch.arange(197.).reshape(1, 197, 1).repeat(1, 1, 192)
            index = 98 if middle else 0
            for size in (224, 384, 592):
                out = interpolate_positions(pos, size, middle)
                count = (size // 16)**2
                self.assertEqual(out.shape, (1, count + 1, 192))
                torch.testing.assert_close(out[:, count // 2 if middle else 0], pos[:, index])
                if size == 224:
                    torch.testing.assert_close(out, pos)

    def test_resolution_and_runtime_identity(self):
        base = {"model": "vim", "dataset": "aid", "seed": 42,
                "data": {"image_size": 224, "data_dir": "/old"}}
        self.assertNotEqual(make_run_id(base), make_run_id({**base, "data": {"image_size": 384}}))
        self.assertEqual(make_run_id(base), make_run_id({**base, "environment": {"gpu_memory": 1}}))

    @patch.dict(os.environ, {"COLAB_RELEASE_TAG": "isolated-test-runtime"})
    @patch("train.default_drive_root", return_value=None)
    def test_persistent_auto_resume_and_cleanup(self, _drive_root):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            for name in ("Airport", "Beach"):
                folder = data / "AID" / name
                folder.mkdir(parents=True)
                for i in range(20):
                    Image.new("RGB", (24, 24), (i * 10, 20, 30)).save(folder / f"{i}.png")
            config = yaml.safe_load(Path("configs/train.yaml").read_text())
            config["data"].update(num_workers=0, download=False)
            config["training"].update(epochs=2, warmup_epochs=0, batch_size=4)
            path = root / "train.yaml"
            path.write_text(yaml.safe_dump(config))
            args = argparse.Namespace(model="resnet", dataset="aid", seed=42, resolution=224,
                                      config=path, data_dir=str(data), artifacts_dir=str(root / "artifacts"),
                                      checkpoints_dir=str(root / "recovery"), weights_dir=str(root / "weights"),
                                      resume=False)
            def tiny(*_):
                return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                           torch.nn.Linear(3, 2))
            from train import run_epoch
            calls = 0
            def interrupt(*values, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise KeyboardInterrupt("session ended")
                return run_epoch(*values, **kwargs)
            with patch("train.build_model", side_effect=tiny), \
                 patch("train.expected_parameter_count", return_value=8), \
                 patch("train.load_pretrained_weights", return_value={"source": "fixture"}) as pretrained:
                with patch("train.run_epoch", side_effect=interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        train_one(args)
                saved = next((root / "recovery").glob("*/last.pt"))
                state = torch.load(saved, weights_only=True)
                self.assertEqual(state["epoch"], 1)
                self.assertIn("scheduler_state_dict", state)
                # Simulate a new Colab session losing every local artifact.
                shutil.rmtree(root / "artifacts")
                from utils import save_checkpoint, atomic_copy
                final_states = []
                def capture(path, value):
                    if Path(path).name == "last.pt" and value["epoch"] == 2:
                        final_states.append(copy.deepcopy(value))
                    return save_checkpoint(path, value)
                with patch("train.save_checkpoint", side_effect=capture):
                    resumed = train_one(args)
                self.assertFalse(saved.exists())
                self.assertEqual(pretrained.call_count, 1)
                record = json.loads(Path(resumed["checkpoint_best"]).with_name("train.json").read_text())
                self.assertEqual(len(record["history"]), 2)
                self.assertEqual(record["resume_sessions"][0]["from_epoch"], 1)
                self.assertTrue((root / "weights" / resumed["run_id"] / "best.pt").is_file())
                # Uninterrupted training must reach the same model and schedule.
                baseline_args = copy.copy(args)
                baseline_args.artifacts_dir = str(root / "baseline")
                baseline_args.checkpoints_dir = None
                baseline_args.weights_dir = None
                with patch("train.save_checkpoint", side_effect=capture):
                    train_one(baseline_args)
                self.assertEqual(len(final_states), 2,
                                 "Both resumed and independent baseline runs must execute")
                for key, value in final_states[0]["model_state_dict"].items():
                    torch.testing.assert_close(value, final_states[1]["model_state_dict"][key],
                                               rtol=0, atol=0)
                self.assertEqual(final_states[0]["scheduler_state_dict"],
                                 final_states[1]["scheduler_state_dict"])
                torch.testing.assert_close(final_states[0]["torch_rng_state"],
                                           final_states[1]["torch_rng_state"], rtol=0, atol=0)

                # A failure saving the final persistent weight must retain recovery.
                failure_args = copy.copy(args)
                failure_args.artifacts_dir = str(root / "failed_save")
                failure_args.weights_dir = str(root / "failed_weights")
                failure_args.checkpoints_dir = str(root / "failed_recovery")
                copies = 0
                def fail_final(source, destination):
                    nonlocal copies
                    copies += 1
                    if copies == 2:
                        raise IOError("persistent storage unavailable")
                    return atomic_copy(source, destination)
                with patch("train.atomic_copy", side_effect=fail_final):
                    with self.assertRaisesRegex(IOError, "persistent storage"):
                        train_one(failure_args)
                pending = next((root / "failed_recovery").glob("*/last.pt"))
                self.assertEqual(torch.load(pending, weights_only=True)["epoch"], 2)
                train_one(failure_args)
                self.assertFalse(pending.exists())



if __name__ == "__main__":
    unittest.main()
