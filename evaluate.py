"""Evaluate one selected checkpoint on its held-out dataset test split."""

import argparse
import json
import platform
import traceback
from datetime import datetime, timezone
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset import create_datasets, split_manifest
from utils import (ROOT, digest, file_sha256, load_best_checkpoint, make_eval_transform,
                   save_json)


def evaluate_one(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint, checkpoint_path = load_best_checkpoint(args.checkpoint, device)
    resolved, run_id = checkpoint["resolved"], checkpoint["run_id"]
    result_dir = Path(args.artifacts_dir) / "runs" / run_id
    result_path = result_dir / "evaluation.json"
    previous = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    if previous and previous.get("status") == "completed" and not args.overwrite:
        raise FileExistsError(f"Evaluation already exists: {result_path}; use --overwrite")
    recorded_path = result_dir / "train.json"
    if not recorded_path.is_file() or checkpoint_path != (result_dir / "best.pt").resolve():
        raise ValueError("Checkpoint and train.json must be in the same run directory")
    recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
    if recorded.get("run_id") != run_id or digest(recorded.get("resolved")) != digest(resolved):
        raise ValueError("Existing train.json differs from checkpoint")
    if recorded.get("checkpoint_sha256") != file_sha256(checkpoint_path):
        raise ValueError("best.pt checksum differs from train.json")

    data = resolved["data"]
    data_dir = args.data_dir if args.data_dir is not None else data["data_dir"]
    batch_size = (args.batch_size if args.batch_size is not None
                  else resolved["training"]["batch_size"])
    num_workers = (args.num_workers if args.num_workers is not None
                   else data["num_workers"])
    precision = args.precision or resolved["training"]["precision"]
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")
    if precision not in {"fp32", "fp16"}:
        raise ValueError("precision must be fp32 or fp16")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("FP16 evaluation requires a CUDA GPU")

    try:
        datasets = create_datasets(data_dir=data_dir, split_seed=data["split_seed"],
                                   eval_transform=make_eval_transform(data),
                                   download=data["download"],
                                   dataset=resolved.get("dataset", "aid"))
        if digest(split_manifest(datasets)) != resolved["split_hash"]:
            raise ValueError("Dataset class mapping or split differs from training")
        loader = DataLoader(datasets["test"], batch_size=batch_size, shuffle=False,
                            num_workers=num_workers,
                            pin_memory=device.type == "cuda")

        total_loss = top1 = top5 = samples = 0
        classes = resolved["model_kwargs"]["num_classes"]
        confusion = torch.zeros(classes, classes, dtype=torch.int64)
        with torch.inference_mode():
            for images, targets in loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                autocast = (torch.autocast("cuda", dtype=torch.float16)
                            if precision == "fp16" else nullcontext())
                with autocast:
                    logits = model(images)
                if logits.shape != (targets.numel(), resolved["model_kwargs"]["num_classes"]):
                    raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")
                loss = F.cross_entropy(logits.float(), targets, reduction="sum")
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite validation loss")
                top = logits.topk(min(5, logits.shape[1]), dim=1).indices
                total_loss += loss.item()
                top1 += (top[:, 0] == targets).sum().item()
                top5 += (top == targets[:, None]).any(dim=1).sum().item()
                predicted = top[:, 0]
                confusion += torch.bincount((targets * classes + predicted).cpu(),
                                            minlength=classes * classes).reshape(classes, classes)
                samples += targets.numel()

        true_positive = confusion.diag().float()
        predicted_count = confusion.sum(dim=0).float()
        actual_count = confusion.sum(dim=1).float()
        precision_by_class = true_positive / predicted_count.clamp_min(1)
        recall_by_class = true_positive / actual_count.clamp_min(1)
        f1_by_class = 2 * precision_by_class * recall_by_class / (
            precision_by_class + recall_by_class).clamp_min(1e-12)

        result = {"run_id": run_id,
                  "status": "completed",
                  "model": resolved["model"],
                  "dataset": resolved.get("dataset", "aid"),
                  "seed": resolved["seed"], "split": "test",
                  "split_hash": resolved["split_hash"],
                  "data_dir": str(Path(data_dir).expanduser().resolve()),
                  "checkpoint": "best.pt",
                  "checkpoint_epoch": checkpoint["epoch"],
                  "checkpoint_dev_top1": checkpoint["dev_top1"],
                  "parameter_count": resolved["parameter_count"],
                  "samples": samples, "loss": total_loss / samples,
                  "top1": 100 * top1 / samples, "top5": 100 * top5 / samples,
                  "macro_precision": 100 * precision_by_class.mean().item(),
                  "macro_recall": 100 * recall_by_class.mean().item(),
                  "macro_f1": 100 * f1_by_class.mean().item(),
                  "precision": precision, "batch_size": batch_size,
                  "num_workers": num_workers, "device": str(device),
                  "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                  "git_revision": resolved["git_revision"],
                  "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                  "environment": {"python": platform.python_version(),
                                  "torch": str(torch.__version__),
                                  "cuda_runtime": torch.version.cuda}}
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
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default=None)
    parser.add_argument("--overwrite", action="store_true")
    print(json.dumps(evaluate_one(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
