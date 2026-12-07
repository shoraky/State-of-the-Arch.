import time
import unittest
from unittest.mock import patch

import torch
import yaml

from benchmark import measure_batch, summarize_batch, validate_config
from utils import ROOT


class FakeEvent:
    def __init__(self, enable_timing):
        self.timestamp = None

    def record(self):
        self.timestamp = time.perf_counter()

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return (other.timestamp - self.timestamp) * 1000


class CountingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, images):
        assert not torch.is_grad_enabled()
        self.calls += 1
        return images.mean(dim=(2, 3))


class BenchmarkTest(unittest.TestCase):
    def test_config_and_summary(self):
        config = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text())
        validate_config(config)
        with self.assertRaisesRegex(ValueError, "batch_sizes"):
            validate_config({**config, "batch_sizes": [32, 32]})
        with self.assertRaisesRegex(ValueError, "repetitions"):
            validate_config({**config, "repetitions": 0})
        result = summarize_batch([1.0, 3.0, 2.0, 4.0], 2, 2**20, 8.0)
        self.assertEqual(result["median_ms_per_batch"], 2.5)
        self.assertEqual(result["p95_ms_per_batch"], 4.0)
        self.assertEqual(result["throughput_images_per_s"], 1000.0)
        self.assertEqual(result["peak_allocated_mib"], 1.0)

    def test_measurement_runs_warmup_latency_and_sustained_throughput(self):
        model = CountingModel().eval()
        images = torch.rand(2, 3, 4, 4)
        with (patch("benchmark.torch.cuda.Event", FakeEvent),
              patch("benchmark.torch.cuda.synchronize") as synchronize,
              patch("benchmark.torch.cuda.reset_peak_memory_stats") as reset,
              patch("benchmark.torch.cuda.max_memory_allocated", return_value=2**20)):
            result = measure_batch(model, images, 3, "fp32", 2, 3)
        self.assertEqual(model.calls, 8)
        self.assertEqual(len(result["times_ms"]), 3)
        self.assertEqual(result["batch_size"], 2)
        self.assertGreater(result["throughput_images_per_s"], 0)
        self.assertEqual(result["peak_allocated_mib"], 1.0)
        synchronize.assert_called_once()
        reset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
