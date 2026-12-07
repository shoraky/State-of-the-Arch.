"""Fine-tune one ImageNet-pretrained model and select its checkpoint on AID validation."""

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
import tempfile
import time
import traceback
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import torchvision
import yaml
from PIL import __version__ as pillow_version
from torch.nn import functional as F
from torchvision import transforms

from dataset import create_dataloaders, split_manifest
from utils import (MODELS, ROOT, PRETRAINED_SOURCES, build_model, digest, file_sha256, load_model_spec,
                   load_pretrained_weights, make_eval_transform, make_run_id, parameter_count,
                   save_checkpoint, save_json)


def validate_config(config):
    data, train = config["data"], config["training"]
    for key in ("epochs", "batch_size", "accumulation_steps"):
        if not isinstance(train[key], int) or train[key] <= 0:
            raise ValueError(f"training.{key} must be a positive integer")
    if not isinstance(data["num_workers"], int) or data["num_workers"] < 0:
        raise ValueError("data.num_workers must be nonnegative")
    if train["optimizer"] not in {"adamw", "sgd"}:
        raise ValueError("optimizer must be adamw or sgd")
    if train["scheduler"] not in {"none", "cosine"}:
        raise ValueError("scheduler must be none or cosine")
    if train["precision"] not in {"fp32", "fp16"}:
        raise ValueError("precision must be fp32 or fp16")
    if train["learning_rate"] <= 0 or train["weight_decay"] < 0:
        raise ValueError("learning_rate must be positive and weight_decay nonnegative")
    if not 0 <= train["momentum"] < 1:
        raise ValueError("momentum must be in [0, 1)")
    if not 0 <= train["min_learning_rate"] <= train["learning_rate"]:
        raise ValueError("min_learning_rate must be between 0 and learning_rate")
    if (not isinstance(train["warmup_epochs"], int) or
            not 0 <= train["warmup_epochs"] < train["epochs"]):
        raise ValueError("warmup_epochs must be less than epochs")
    if train["grad_clip_norm"] is not None and train["grad_clip_norm"] <= 0:
        raise ValueError("grad_clip_norm must be positive or null")
    if not 0 <= data["horizontal_flip"] <= 1:
        raise ValueError("invalid augmentation settings")
    norm = data["normalization"]
    if norm is not None and (len(norm["mean"]) != 3 or len(norm["std"]) != 3 or
                             any(value <= 0 for value in norm["std"])):
        raise ValueError("normalization requires RGB mean and positive std")


def make_transforms(data, image_size):
    train_ops = [transforms.RandomResizedCrop(image_size)]
    if data["horizontal_flip"]:
        train_ops.append(transforms.RandomHorizontalFlip(data["horizontal_flip"]))
    train_ops.append(transforms.ToTensor())
    if data["normalization"] is not None:
        normalizer = transforms.Normalize(**data["normalization"])
        train_ops.append(normalizer)
    return transforms.Compose(train_ops), make_eval_transform(data)


def learning_rate(train, epoch):
    base, warmup = train["learning_rate"], train["warmup_epochs"]
    if epoch < warmup:
        return base * (epoch + 1) / warmup
    if train["scheduler"] == "none":
        return base
    progress = (epoch - warmup) / max(1, train["epochs"] - warmup - 1)
    return train["min_learning_rate"] + 0.5 * (base - train["min_learning_rate"]) * (
        1 + math.cos(math.pi * progress))


def run_epoch(model, loader, device, precision, optimizer=None, scaler=None,
              accumulation_steps=1, grad_clip_norm=None, progress=None):
    training = optimizer is not None
    model.train(training)
    if training:
        optimizer.zero_grad(set_to_none=True)
    total_loss = top1 = top5 = samples = 0
    next_update = time.monotonic() + 30
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for index, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            autocast = (torch.autocast("cuda", dtype=torch.float16)
                        if precision == "fp16" else nullcontext())
            with autocast:
                logits = model(images)
                loss = F.cross_entropy(logits.float(), targets)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss at batch {index}")
            count = targets.numel()
            if training:
                group_start = (index // accumulation_steps) * accumulation_steps
                remaining = len(loader) - group_start
                group_size = min(accumulation_steps, remaining)
                group_samples = min(len(loader.dataset) - group_start * loader.batch_size,
                                    group_size * loader.batch_size)
                scaler.scale(loss * count / group_samples).backward()
                if (index + 1) % accumulation_steps == 0 or index + 1 == len(loader):
                    if grad_clip_norm is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            total_loss += loss.detach().item() * count
            top = logits.detach().topk(min(5, logits.shape[1]), dim=1).indices
            top1 += (top[:, 0] == targets).sum().item()
            top5 += (top == targets[:, None]).any(dim=1).sum().item()
            samples += count
            if progress and index + 1 < len(loader) and time.monotonic() >= next_update:
                print(f"{progress} batch {index + 1}/{len(loader)} "
                      f"({100 * (index + 1) / len(loader):.0f}%)", flush=True)
                next_update = time.monotonic() + 30
    return {"loss": total_loss / samples, "top1": 100 * top1 / samples,
            "top5": 100 * top5 / samples, "samples": samples}


def source_hash(model_name):
    sha = hashlib.sha256()
    for path in (ROOT / "train.py", ROOT / "dataset.py", ROOT / "utils.py",
                 ROOT / "models" / f"{model_name}.py"):
        sha.update(path.name.encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()


def numpy_rng_state():
    name, values, position, has_gauss, cached = np.random.get_state()
    return name, values.tolist(), position, has_gauss, cached


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def train_one(args):
    if args.seed < 0:
        raise ValueError("seed must be nonnegative")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    settings = dict(config["training"])
    validate_config({**config, "training": settings})
    model_kwargs, expected_parameters, image_size = load_model_spec(args.model)
    data = dict(config["data"])
    if data["image_size"] != image_size:
        raise ValueError(f"data.image_size must match {args.model} input_size ({image_size})")
    if args.data_dir is not None:
        data["data_dir"] = args.data_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if settings["precision"] == "fp16" and device.type != "cuda":
        raise ValueError("FP16 training requires a CUDA GPU")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    train_transform, eval_transform = make_transforms(data, image_size)
    loaders = create_dataloaders(
        data_dir=data["data_dir"], batch_size=settings["batch_size"],
        split_seed=data["split_seed"],
        num_workers=data["num_workers"], train_transform=train_transform,
        eval_transform=eval_transform, download=data["download"],
        shuffle_seed=args.seed)
    split = split_manifest({name: loaders[name].dataset for name in ("train", "val", "test")})
    model = build_model(args.model, model_kwargs).to(device)
    parameters = parameter_count(model)
    if expected_parameters is not None and parameters != expected_parameters:
        raise RuntimeError(f"Parameter count {parameters} != configured {expected_parameters}")
    try:
        git_revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, check=False).stdout.strip() or None
    except FileNotFoundError:
        git_revision = None
    resolved = {"model": args.model,
                "seed": args.seed, "model_kwargs": model_kwargs,
                "data": data, "training": settings, "parameter_count": parameters,
                "effective_batch_size": (settings["batch_size"] *
                                         settings["accumulation_steps"]),
                "split_hash": digest(split), "source_hash": source_hash(args.model),
                "pretrained": PRETRAINED_SOURCES[args.model],
                "git_revision": git_revision,
                "environment": {"python": platform.python_version(),
                                "torch": str(torch.__version__),
                                "torchvision": str(torchvision.__version__),
                                "numpy": np.__version__,
                                "pillow": pillow_version,
                                "pyyaml": yaml.__version__,
                                "mamba_ssm": package_version("mamba-ssm"),
                                "cuda_runtime": torch.version.cuda,
                                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                                "gpu_capability": (torch.cuda.get_device_capability(0)
                                                   if device.type == "cuda" else None),
                                "gpu_memory_bytes": (torch.cuda.get_device_properties(0).total_memory
                                                     if device.type == "cuda" else None)}}
    run_id = make_run_id(resolved)
    artifacts_root = Path(args.artifacts_dir).resolve()
    checkpoints_root = Path(args.checkpoints_dir).resolve()
    if (checkpoints_root.is_relative_to(ROOT.resolve()) or
            checkpoints_root.is_relative_to(artifacts_root)):
        raise ValueError("checkpoints_dir must be outside the repository and artifacts_dir")
    result_dir = artifacts_root / "runs" / run_id
    best_path = result_dir / "best.pt"
    last_path = checkpoints_root / run_id / "last.pt"
    record_path = result_dir / "train.json"
    if args.resume:
        if not last_path.is_file() or not record_path.is_file() or not best_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {last_path}, {record_path}, and {best_path}")
        if json.loads(record_path.read_text(encoding="utf-8"))["status"] == "completed":
            raise RuntimeError(f"Run already completed: {run_id}")
    elif result_dir.exists() or last_path.exists():
        raise FileExistsError(f"Run already exists: {run_id}; use --resume if incomplete")
    pretrained_checkpoint = (load_pretrained_weights(args.model, model)
                             if not args.resume else None)
    result_dir.mkdir(parents=True, exist_ok=True)
    record = {"run_id": run_id, "status": "running", "resolved": resolved,
              "history": [], "checkpoint": "best.pt"}
    if pretrained_checkpoint is not None:
        record["pretrained_checkpoint"] = pretrained_checkpoint
    elif args.resume:
        record["pretrained_checkpoint"] = json.loads(
            record_path.read_text(encoding="utf-8")).get("pretrained_checkpoint")
    if not args.resume:
        save_json(record_path, record)

    if settings["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                     weight_decay=settings["weight_decay"])
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning_rate"],
                                   momentum=settings["momentum"],
                                   weight_decay=settings["weight_decay"])
    scaler_class = getattr(torch.amp, "GradScaler", None)
    scaler = (scaler_class("cuda", enabled=settings["precision"] == "fp16")
              if scaler_class is not None else
              torch.cuda.amp.GradScaler(enabled=settings["precision"] == "fp16"))
    start_epoch, best_top1, best_epoch, history, elapsed = 0, -1.0, 0, [], 0.0
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["resolved"] != resolved:
            raise ValueError("Resume configuration or environment differs from checkpoint")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        loaders["train"].generator.set_state(state["loader_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        random.setstate(state["python_rng_state"])
        numpy_state = state["numpy_rng_state"]
        np.random.set_state((numpy_state[0],
                             np.asarray(numpy_state[1], dtype=np.uint32),
                             *numpy_state[2:]))
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        start_epoch = state["epoch"]
        best_top1, best_epoch = state["best_dev_top1"], state["best_epoch"]
        history, elapsed = state["history"], state["elapsed_seconds"]
        record.update(history=history, best_epoch=best_epoch,
                      best_dev_top1=best_top1, training_seconds=elapsed)
        save_json(record_path, record)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"{run_id} start {args.model} seed={args.seed} "
          f"epochs={settings['epochs']} resume_from={start_epoch} "
          f"train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)}",
          flush=True)
    try:
        for epoch in range(start_epoch, settings["epochs"]):
            lr = learning_rate(settings, epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            train_metrics = run_epoch(model, loaders["train"], device,
                                      settings["precision"], optimizer, scaler,
                                      settings["accumulation_steps"],
                                      settings["grad_clip_norm"],
                                      progress=f"{run_id} epoch {epoch + 1}/{settings['epochs']} train")
            dev_metrics = run_epoch(model, loaders["val"], device,
                                    settings["precision"],
                                    progress=f"{run_id} epoch {epoch + 1}/{settings['epochs']} val")
            if device.type == "cuda":
                torch.cuda.synchronize()
            epoch_seconds = time.perf_counter() - start
            elapsed += epoch_seconds
            history.append({"epoch": epoch + 1, "learning_rate": lr,
                            "train_loss": train_metrics["loss"],
                            "train_top1": train_metrics["top1"],
                            "train_top5": train_metrics["top5"],
                            "dev_loss": dev_metrics["loss"],
                            "dev_top1": dev_metrics["top1"],
                            "dev_top5": dev_metrics["top5"],
                            "epoch_seconds": epoch_seconds})
            if dev_metrics["top1"] > best_top1:
                best_top1, best_epoch = dev_metrics["top1"], epoch + 1
                save_checkpoint(best_path, {
                    "model_state_dict": model.state_dict(), "resolved": resolved,
                    "run_id": run_id, "epoch": best_epoch,
                    "dev_top1": best_top1})
            save_checkpoint(last_path, {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": numpy_rng_state(),
                "loader_rng_state": loaders["train"].generator.get_state(),
                "resolved": resolved, "epoch": epoch + 1,
                "best_dev_top1": best_top1, "best_epoch": best_epoch,
                "history": history, "elapsed_seconds": elapsed})
            record.update(history=history, best_epoch=best_epoch,
                          best_dev_top1=best_top1, training_seconds=elapsed)
            save_json(record_path, record)
            print(f"{run_id} epoch {epoch + 1}/{settings['epochs']} done "
                  f"train_loss={train_metrics['loss']:.4f} "
                  f"train_top1={train_metrics['top1']:.2f}% "
                  f"dev_loss={dev_metrics['loss']:.4f} "
                  f"dev_top1={dev_metrics['top1']:.2f}% "
                  f"best={best_top1:.2f}% time={epoch_seconds:.0f}s", flush=True)
        summary = {"run_id": run_id, "status": "completed",
                   "best_epoch": best_epoch, "best_dev_top1": best_top1,
                   "training_seconds": elapsed,
                   "peak_training_memory_mib": (
                       torch.cuda.max_memory_allocated() / 2**20
                       if device.type == "cuda" else None),
                   "checkpoint": "best.pt", "checkpoint_sha256": file_sha256(best_path),
                   "checkpoint_bytes": best_path.stat().st_size}
        record.update(summary)
        save_json(record_path, record)
        last_path.unlink(missing_ok=True)
        return {**summary, "checkpoint_best": str(best_path)}
    except Exception as error:
        record.update(status="failed", error=repr(error),
                      traceback=traceback.format_exc())
        save_json(record_path, record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "train.yaml"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--checkpoints-dir", default=str(
        Path(tempfile.gettempdir()) / "state-of-the-arch-checkpoints"))
    parser.add_argument("--resume", action="store_true")
    print(json.dumps(train_one(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
