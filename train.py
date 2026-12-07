"""Fine-tune an independently initialized dataset/model/resolution/seed experiment."""

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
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
from tqdm import tqdm

from dataset import create_dataloaders, split_manifest
from utils import (MODELS, ROOT, PRETRAINED_SOURCES, build_model, digest, file_sha256, load_model_spec,
                   atomic_copy, default_drive_root, experiment_identity, RESOLUTIONS, expected_parameter_count, load_pretrained_weights, make_eval_transform, make_run_id, parameter_count,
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
            if progress is not None:
                phase = "train" if training else "val"
                progress.set_postfix_str(
                    f"{phase} loss={total_loss / samples:.4f} top1={100 * top1 / samples:.2f}%",
                    refresh=False)
                progress.update(1)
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
    print(f"[PREPARE] model={args.model} resolution={args.resolution or 'config'} "
          f"seed={args.seed}", flush=True)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    settings = dict(config["training"])
    validate_config({**config, "training": settings})
    data = dict(config["data"])
    image_size = args.resolution or data["image_size"]
    model_kwargs, _, image_size = load_model_spec(args.model, image_size)
    data["image_size"] = image_size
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
        shuffle_seed=args.seed, dataset=args.dataset)
    split = split_manifest({name: loaders[name].dataset for name in ("train", "val", "test")})
    split_counts = {name: len(loaders[name].dataset)
                    for name in ("train", "val", "test")}
    classes = loaders["train"].dataset.dataset.classes
    model_kwargs["num_classes"] = len(classes)
    expected_parameters = expected_parameter_count(args.model, len(classes), image_size)
    print(f"[PREPARE] Building {args.model} at {image_size} on {device}", flush=True)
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
    resolved = {"model": args.model, "dataset": args.dataset,
                "seed": args.seed, "model_kwargs": model_kwargs,
                "data": data, "training": settings, "parameter_count": parameters,
                "effective_batch_size": (settings["batch_size"] *
                                         settings["accumulation_steps"]),
                "split_hash": digest(split), "split_counts": split_counts,
                "source_hash": source_hash(args.model),
                "pretrained": PRETRAINED_SOURCES[args.model],
                "git_revision": git_revision,
                "implementation": ({"source": "https://github.com/hustvl/Vim",
                                    "revision": "dd0358ad1e42701f22afbefa0717cc8825cf9f45",
                                    "cuda_path": "official_BiMamba_v2_no_out_proj_fused_add_rmsnorm",
                                    "adaptations": ["modern_AMP", "causal_conv1d_cpp_wrappers"]}
                                   if args.model == "vim" else {"definition": "local"}),
                "environment": {"platform": platform.platform(),
                                "python": platform.python_version(),
                                "torch": str(torch.__version__),
                                "torchvision": str(torchvision.__version__),
                                "numpy": np.__version__,
                                "pillow": pillow_version,
                                "pyyaml": yaml.__version__,
                                "mamba_ssm": package_version("mamba-ssm"),
                                "causal_conv1d": package_version("causal-conv1d"),
                                "triton": package_version("triton"),
                                "einops": package_version("einops"),
                                "cudnn": torch.backends.cudnn.version(),
                                "cuda_runtime": torch.version.cuda,
                                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                                "gpu_capability": (torch.cuda.get_device_capability(0)
                                                   if device.type == "cuda" else None),
                                "gpu_memory_bytes": (torch.cuda.get_device_properties(0).total_memory
                                                     if device.type == "cuda" else None)}}
    run_id = make_run_id(resolved)
    artifacts_root = Path(args.artifacts_dir).expanduser().resolve()
    result_dir = artifacts_root / "runs" / run_id
    best_path, record_path = result_dir / "best.pt", result_dir / "train.json"
    drive_root = default_drive_root()
    weights_root = args.weights_dir or (drive_root / "weights" if drive_root else None)
    weights_dir = Path(weights_root).expanduser().resolve() / run_id if weights_root else None
    recovery_root = args.checkpoints_dir or (drive_root / "checkpoints" if drive_root else None)
    last_path = ((Path(recovery_root).expanduser().resolve() / run_id / "last.pt")
                 if recovery_root else result_dir / "last.pt")
    if last_path == best_path or (weights_dir and weights_dir / "best.pt" == last_path):
        raise ValueError("Recovery and final weights must have different paths")
    if weights_dir:
        weights_dir.mkdir(parents=True, exist_ok=True)
    existing_progress = False
    for source in (record_path, weights_dir / "train.json" if weights_dir else record_path):
        if source.is_file():
            existing = json.loads(source.read_text(encoding="utf-8"))
            if experiment_identity(existing["resolved"]) != experiment_identity(resolved):
                raise ValueError("Run identity collision")
            existing_progress = existing_progress or bool(existing.get("history"))
            if existing.get("status") == "completed":
                if not best_path.is_file() and weights_dir:
                    atomic_copy(weights_dir / "best.pt", best_path)
                if not best_path.is_file() or file_sha256(best_path) != existing["checkpoint_sha256"]:
                    raise RuntimeError("Completed run's final weights are missing or corrupted")
                if weights_dir:
                    persistent_best = weights_dir / "best.pt"
                    if not persistent_best.is_file() or file_sha256(persistent_best) != existing["checkpoint_sha256"]:
                        atomic_copy(best_path, persistent_best)
                    save_json(weights_dir / "train.json", existing)
                last_path.unlink(missing_ok=True)
                save_json(record_path, existing)
                return {"run_id": run_id, "status": "completed", "checkpoint_best": str(best_path)}
    print(f"[PREPARE] Run {run_id}; checking recovery state", flush=True)
    state = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.is_file() else None
    if state is None and (best_path.exists() or existing_progress):
        raise RuntimeError("Incomplete run has selected weights but no recovery state; files were preserved")
    if args.resume and state is None:
        raise FileNotFoundError(f"No compatible recovery checkpoint: {last_path}")
    if state is not None:
        if experiment_identity(state["resolved"]) != experiment_identity(resolved):
            raise ValueError("Incompatible recovery checkpoint; saved state was preserved")
        old_env, new_env = state["resolved"]["environment"], resolved["environment"]
        for key in ("python", "torch", "torchvision", "numpy", "mamba_ssm", "causal_conv1d", "triton", "cuda_runtime", "gpu"):
            if old_env[key] != new_env[key]:
                raise ValueError(f"Resume runtime differs for {key}; restore original versions")
        resolved = state["resolved"]
        record = state["record"]
        record["status"] = "running"
        record.setdefault("resume_sessions", []).append({"environment": new_env,
                                                          "from_epoch": state["epoch"]})
        best = state.get("best_checkpoint")
        if best is not None:
            save_checkpoint(best_path, best)
        else:
            best_path.unlink(missing_ok=True)
    else:
        record = {"run_id": run_id, "status": "running", "resolved": resolved,
                  "history": [], "checkpoint": "best.pt", "split_manifest": split,
                  "pretrained_checkpoint": load_pretrained_weights(args.model, model)}
    result_dir.mkdir(parents=True, exist_ok=True)
    save_json(record_path, record)
    if weights_dir:
        save_json(weights_dir / "train.json", record)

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
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: learning_rate(settings, epoch) / settings["learning_rate"])
    start_epoch, best_top1, best_epoch, history, elapsed = 0, -1.0, 0, [], 0.0
    if state is not None:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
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

    def recovery():
        best = torch.load(best_path, map_location="cpu", weights_only=True) if best_path.is_file() else None
        save_checkpoint(last_path, {
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "python_rng_state": random.getstate(), "numpy_rng_state": numpy_rng_state(),
            "loader_rng_state": loaders["train"].generator.get_state(),
            "resolved": resolved, "epoch": start_epoch, "best_dev_top1": best_top1,
            "best_epoch": best_epoch, "history": history, "elapsed_seconds": elapsed,
            "best_checkpoint": best, "record": record})

    # Initial state also permits recovery from an interruption in the first epoch.
    if state is None:
        print(f"[PREPARE] Saving initial recovery checkpoint: {last_path}", flush=True)
        recovery()
        print("[PREPARE] Initial checkpoint saved; beginning training", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"{run_id} start {args.model} seed={args.seed} "
          f"epochs={settings['epochs']} resume_from={start_epoch} "
          f"train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)}",
          flush=True)
    try:
        for epoch in range(start_epoch, settings["epochs"]):
            lr = optimizer.param_groups[0]["lr"]
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            with tqdm(total=len(loaders["train"]) + len(loaders["val"]),
                      desc=f"{args.model} {image_size} | Epoch {epoch + 1}/{settings['epochs']}",
                      unit="batch", dynamic_ncols=True, mininterval=0.5,
                      leave=True, ascii=True) as epoch_progress:
                train_metrics = run_epoch(model, loaders["train"], device,
                                          settings["precision"], optimizer, scaler,
                                          settings["accumulation_steps"],
                                          settings["grad_clip_norm"],
                                          progress=epoch_progress)
                dev_metrics = run_epoch(model, loaders["val"], device,
                                        settings["precision"],
                                        progress=epoch_progress)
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
                    if weights_dir is not None:
                        atomic_copy(best_path, weights_dir / "best.pt")
                scheduler.step()
                start_epoch = epoch + 1
                record.update(history=history, best_epoch=best_epoch,
                              best_dev_top1=best_top1, training_seconds=elapsed)
                recovery()
                save_json(record_path, record)
                if weights_dir is not None:
                    save_json(weights_dir / "train.json", record)
                epoch_progress.set_postfix_str(
                    f"train={train_metrics['loss']:.4f}/{train_metrics['top1']:.2f}% "
                    f"val={dev_metrics['loss']:.4f}/{dev_metrics['top1']:.2f}% "
                    f"best={best_top1:.2f}% time={epoch_seconds:.0f}s", refresh=False)
        summary = {"run_id": run_id, "status": "completed",
                   "best_epoch": best_epoch, "best_dev_top1": best_top1,
                   "training_seconds": elapsed,
                   "peak_training_memory_mib": (
                       torch.cuda.max_memory_allocated() / 2**20
                       if device.type == "cuda" else None),
                   "checkpoint": "best.pt", "checkpoint_sha256": file_sha256(best_path),
                   "checkpoint_bytes": best_path.stat().st_size}
        if weights_dir is not None:
            atomic_copy(best_path, weights_dir / "best.pt")
        # Read back the selected weights before deleting the only recovery state.
        verification = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(verification["model_state_dict"], strict=True)
        if weights_dir and file_sha256(weights_dir / "best.pt") != summary["checkpoint_sha256"]:
            raise IOError("Final persistent weight checksum mismatch; recovery retained")
        record.update(summary)
        save_json(record_path, record)
        if weights_dir is not None:
            save_json(weights_dir / "train.json", record)
        last_path.unlink(missing_ok=True)
        if last_path.parent != result_dir and not any(last_path.parent.iterdir()):
            last_path.parent.rmdir()
        return {**summary, "checkpoint_best": str(best_path),
                "checkpoint_drive": str(weights_dir / "best.pt") if weights_dir else None}
    except BaseException as error:
        record.update(status="failed", error=repr(error),
                      traceback=traceback.format_exc())
        save_json(record_path, record)
        if weights_dir is not None:
            save_json(weights_dir / "train.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--dataset", choices=("aid",), default="aid")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=None)
    parser.add_argument("--config", default=str(ROOT / "configs" / "train.yaml"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--checkpoints-dir", default=None,
                        help="Default: persistent Colab Drive or local artifacts run directory")
    parser.add_argument("--weights-dir", default=None,
                        help="Optional persistent directory for best.pt and train.json")
    parser.add_argument("--resume", action="store_true")
    print(json.dumps(train_one(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
