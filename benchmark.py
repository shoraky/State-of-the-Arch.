"""Benchmark one fine-tuned checkpoint on a single NVIDIA T4 GPU."""

import argparse
import json
import math
import platform
import statistics
import traceback
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
import yaml

from utils import ROOT, digest, file_sha256, load_best_checkpoint, save_json


def validate_config(config):
    if config.get("precision") not in {"fp32", "fp16"}:
        raise ValueError("precision must be fp32 or fp16")
    sizes = config.get("batch_sizes")
    if (not isinstance(sizes, list) or not sizes or 1 not in sizes or
            any(type(size) is not int or size < 1 for size in sizes) or
            len(set(sizes)) != len(sizes)):
        raise ValueError("batch_sizes must be unique positive integers including 1")
    for key in ("warmup_iterations", "repetitions"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config.get("input_seed")) is not int or config["input_seed"] < 0:
        raise ValueError("input_seed must be a nonnegative integer")


def summarize_batch(times_ms, batch_size, peak_bytes, throughput_total_ms):
    if not times_ms or any(not math.isfinite(value) or value <= 0 for value in times_ms):
        raise ValueError("Measured times must be finite and positive")
    if not math.isfinite(throughput_total_ms) or throughput_total_ms <= 0:
        raise ValueError("Throughput time must be finite and positive")
    ordered = sorted(times_ms)
    return {"batch_size": batch_size,
            "median_ms_per_batch": statistics.median(ordered),
            "p95_ms_per_batch": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "throughput_images_per_s": 1000 * batch_size * len(times_ms) / throughput_total_ms,
            "throughput_total_ms": throughput_total_ms,
            "peak_allocated_mib": peak_bytes / 2**20,
            "times_ms": times_ms}


def measure_batch(model, images, num_classes, precision, warmup_iterations, repetitions):
    """Time only the GPU forward path with input and model already resident."""
    device = images.device
    context = (torch.autocast("cuda", dtype=torch.float16)
               if precision == "fp16" else nullcontext())
    with torch.inference_mode(), context:
        for _ in range(warmup_iterations):
            output = model(images)
        if output.shape != (images.shape[0], num_classes):
            raise ValueError(f"Unexpected model output shape: {tuple(output.shape)}")
        del output
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        times_ms = []
        for _ in range(repetitions):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            output = model(images)
            end.record()
            end.synchronize()
            times_ms.append(start.elapsed_time(end))
            del output
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repetitions):
            output = model(images)
            del output
        end.record()
        end.synchronize()
        throughput_total_ms = start.elapsed_time(end)
        peak_bytes = torch.cuda.max_memory_allocated(device)
    return summarize_batch(times_ms, images.shape[0], peak_bytes,
                           throughput_total_ms)


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def benchmark_one(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Benchmark requires a CUDA GPU; official comparisons require NVIDIA T4")
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(device)
    if "T4" not in gpu:
        raise RuntimeError(f"Benchmark requires NVIDIA T4, found {gpu}")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    validate_config(config)
    model, checkpoint, checkpoint_path = load_best_checkpoint(args.checkpoint, device)
    resolved, run_id = checkpoint["resolved"], checkpoint["run_id"]
    result_dir = Path(args.artifacts_dir) / "runs" / run_id
    result_path = result_dir / "benchmark.json"
    previous = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    if previous and previous.get("status") == "completed" and not args.overwrite:
        raise FileExistsError(f"Benchmark already exists: {result_path}; use --overwrite")
    recorded_path = result_dir / "train.json"
    if not recorded_path.is_file() or checkpoint_path != (result_dir / "best.pt").resolve():
        raise ValueError("Checkpoint and train.json must be in the same run directory")
    recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
    if recorded.get("run_id") != run_id or digest(recorded.get("resolved")) != digest(resolved):
        raise ValueError("Existing train.json differs from checkpoint")
    if recorded.get("checkpoint_sha256") != file_sha256(checkpoint_path):
        raise ValueError("best.pt checksum differs from train.json")

    image_size = resolved["data"]["image_size"]
    num_classes = resolved["model_kwargs"]["num_classes"]
    try:
        batches = []
        for batch_size in config["batch_sizes"]:
            generator = torch.Generator(device=device).manual_seed(config["input_seed"])
            images = torch.rand((batch_size, 3, image_size, image_size),
                                device=device, generator=generator)
            normalization = resolved["data"]["normalization"]
            if normalization is not None:
                mean = images.new_tensor(normalization["mean"]).view(1, 3, 1, 1)
                std = images.new_tensor(normalization["std"]).view(1, 3, 1, 1)
                images.sub_(mean).div_(std)
                del mean, std
            measurement = measure_batch(
                model, images, num_classes, config["precision"],
                config["warmup_iterations"], config["repetitions"])
            batches.append(measurement)
            print(f"{run_id} batch={batch_size} "
                  f"median={measurement['median_ms_per_batch']:.3f} ms "
                  f"throughput={measurement['throughput_images_per_s']:.1f} images/s",
                  flush=True)
            del images
            torch.cuda.synchronize(device)

        latency = next(batch for batch in batches if batch["batch_size"] == 1)
        result = {"run_id": run_id, "status": "completed",
                  "model": resolved["model"],
                  "dataset": resolved.get("dataset", "aid"),
                  "seed": resolved["seed"], "checkpoint": "best.pt",
                  "checkpoint_epoch": checkpoint["epoch"],
                  "parameter_count": resolved["parameter_count"],
                  "precision": config["precision"],
                  "warmup_iterations": config["warmup_iterations"],
                  "repetitions": config["repetitions"],
                  "input_seed": config["input_seed"],
                  "resolution": image_size,
                  "input_shape": [3, image_size, image_size],
                  "input_source": "fixed_seed_random_rgb_with_saved_normalization",
                  "measurement_boundary": "GPU_resident_input_to_GPU_resident_logits",
                  "timing_method": "CUDA_events_synchronized_per_forward",
                  "latency_median_ms_per_image": latency["median_ms_per_batch"],
                  "latency_p95_ms_per_image": latency["p95_ms_per_batch"],
                  "peak_inference_memory_mib": latency["peak_allocated_mib"],
                  "batches": batches, "device": str(device), "gpu": gpu,
                  "gpu_capability": torch.cuda.get_device_capability(device),
                  "gpu_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                  "environment": {"python": platform.python_version(),
                                  "torch": str(torch.__version__),
                                  "cuda_runtime": torch.version.cuda,
                                  "cudnn": torch.backends.cudnn.version(),
                                  "cudnn_benchmark": torch.backends.cudnn.benchmark,
                                  "mamba_ssm": package_version("mamba-ssm")},
                  "git_revision": resolved["git_revision"],
                  "benchmarked_at_utc": datetime.now(timezone.utc).isoformat()}
        save_json(result_path, result)
        return result
    except Exception as error:
        failure = {"run_id": run_id, "status": "failed", "checkpoint": "best.pt",
                   "error": repr(error), "traceback": traceback.format_exc()}
        if previous and previous.get("status") == "completed":
            failure["previous_result"] = previous
        save_json(result_path, failure)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "benchmark.yaml"))
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--overwrite", action="store_true")
    print(json.dumps(benchmark_one(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
