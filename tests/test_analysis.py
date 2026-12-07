import json
import tempfile
import unittest
from pathlib import Path

from analysis import analyze
from utils import file_sha256, make_run_id, save_json


def make_run(runs_dir, model, seed=42, split="fixed", data_dir="data", dataset="aid", resolution=224):
    resolved = {"model": model, "dataset": dataset, "seed": seed, "parameter_count": 100,
                "pretrained": {"url": f"official/{model}"}, "split_hash": split,
                "split_counts": {"train": 70, "val": 15, "test": 15},
                "data": {"image_size": resolution, "data_dir": data_dir},
                "training": {"epochs": 2}}
    run_id = make_run_id(resolved)
    directory = runs_dir / run_id
    directory.mkdir(parents=True)
    (directory / "best.pt").write_bytes(b"checkpoint")
    save_json(directory / "train.json", {
        "run_id": run_id, "status": "completed", "resolved": resolved,
        "checkpoint_sha256": file_sha256(directory / "best.pt"),
        "best_epoch": 2, "best_dev_top1": 70, "training_seconds": 60,
        "history": [{"epoch": 1, "dev_top1": 60}, {"epoch": 2, "dev_top1": 70}]})
    save_json(directory / "evaluation.json", {
        "run_id": run_id, "status": "completed", "model": model, "seed": seed,
        "parameter_count": 100, "split": "test", "split_hash": split,
        "samples": resolved["split_counts"]["test"], "checkpoint_epoch": 2, "precision": "fp32",
        "top1": 68, "top5": 90, "macro_precision": 66,
        "macro_recall": 67, "macro_f1": 65})
    save_json(directory / "benchmark.json", {
        "run_id": run_id, "status": "completed", "model": model, "seed": seed,
        "parameter_count": 100, "checkpoint_epoch": 2,
        "precision": "fp16", "gpu": "Tesla T4", "batches": [
            {"batch_size": 1, "median_ms_per_batch": 2,
             "peak_allocated_mib": 30, "throughput_images_per_s": 500},
            {"batch_size": 32, "median_ms_per_batch": 10,
             "peak_allocated_mib": 40, "throughput_images_per_s": 3200}]})
    return directory


class AnalysisTest(unittest.TestCase):
    def test_three_models_and_test_isolation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs, output = root / "runs", root / "analysis"
            directories = [make_run(runs, name, data_dir=f"/runtime/{name}/data")
                           for name in ("resnet", "deit", "vim")]
            directories.extend(make_run(runs, name, resolution=size)
                               for size in (384, 592)
                               for name in ("resnet", "deit", "vim"))
            manifest = analyze(runs, output)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(len(json.loads((output / "analysis.json").read_text())["summary"]), 9)
            evaluation_path = directories[0] / "evaluation.json"
            evaluation = json.loads(evaluation_path.read_text())
            evaluation["split"] = "val"
            save_json(evaluation_path, evaluation)
            manifest = analyze(runs, output)
            self.assertEqual(manifest["status"], "incomplete")
            self.assertEqual(manifest["comparable_runs"], 8)
            self.assertTrue(any(issue["run_id"] == directories[0].name
                                for issue in manifest["issues"]))


if __name__ == "__main__":
    unittest.main()
