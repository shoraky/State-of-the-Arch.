"""Shared model construction and checkpoint helpers."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

import torch
import yaml
from torchvision import transforms


ROOT = Path(__file__).resolve().parent
MODELS = {
    "resnet": ("models.resnet", "ResNet"),
    "deit": ("models.deit", "DeiT"),
    "vim": ("models.vim", "Vim"),
}
PRETRAINED_SOURCES = {
    "resnet": {
        "name": "ResNet18_Weights.IMAGENET1K_V1",
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "sha256_prefix": "f37072fd",
        "license": "BSD-3-Clause",
    },
    "deit": {
        "name": "deit_tiny_patch16_224 (non-distilled)",
        "url": "https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth",
        "sha256": "a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97",
        "license": "Apache-2.0",
    },
    "vim": {
        "name": "Vim-tiny-midclstok, 76.1% ImageNet-1K",
        "url": "https://huggingface.co/hustvl/Vim-tiny-midclstok/resolve/main/vim_t_midclstok_76p1acc.pth",
        "sha256": "fedb1e60267f3bc7b2a8443f2ddead8d39e019d10247a87252162b3789801fd5",
        "license": "Apache-2.0",
    },
}


RESOLUTIONS = (224, 384, 592)


def load_model_spec(name, image_size=None):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    config = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    if config["architecture"] != name:
        raise ValueError(f"Invalid model config for {name}")
    size = config["input_size"] if image_size is None else image_size
    if size not in RESOLUTIONS:
        raise ValueError(f"Resolution must be one of {RESOLUTIONS}")
    kwargs = dict(config["model_kwargs"])
    if name != "resnet":
        kwargs["image_size"] = size
    kwargs["num_classes"] = config["num_classes"]
    extra = 0 if name == "resnet" else ((size // 16)**2 - 196) * 192
    return kwargs, config["expected_parameters"] + extra, size


def expected_parameter_count(name, num_classes, image_size=224):
    """Adjust configured classifier parameter count for a dataset's class count."""
    kwargs, expected, _ = load_model_spec(name, image_size)
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    if name == "resnet":
        features = 512
    elif name == "deit":
        features = 192
    else:
        features = 192
    return expected + (num_classes - kwargs["num_classes"]) * (features + 1)


def build_model(name, kwargs):
    from importlib import import_module

    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    module, cls = MODELS[name]
    return getattr(import_module(module), cls)(**kwargs)


def _download_pretrained(name):
    source = PRETRAINED_SOURCES[name]
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / source["url"].rsplit("/", 1)[-1]
    expected = source.get("sha256", source.get("sha256_prefix"))
    if path.exists() and file_sha256(path).startswith(expected):
        return path
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        print(f"[PRETRAINED] Downloading official {name} checkpoint: {source['url']}", flush=True)
        with urllib.request.urlopen(source["url"], timeout=60) as response, staging.open("wb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        if not file_sha256(staging).startswith(expected):
            raise RuntimeError(f"Official {name} checkpoint SHA-256 mismatch")
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def load_pretrained_weights(name, model):
    """Strictly initialize backbone from an official ImageNet-1K checkpoint."""
    if name not in PRETRAINED_SOURCES:
        raise ValueError(f"No pretrained source configured for {name}")
    print(f"[PRETRAINED] Verifying official {name} weights", flush=True)
    path = _download_pretrained(name)
    # Only hashes of trusted official URLs are accepted before unpickling.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict):
        raise RuntimeError(f"Invalid {name} checkpoint state dictionary")
    expected_head = {"fc.weight", "fc.bias"} if name == "resnet" else {"head.weight", "head.bias"}
    model_state = model.state_dict()
    if not expected_head.issubset(state):
        raise RuntimeError(f"{name} official checkpoint is missing its ImageNet-1K head")
    head_weight = state["fc.weight" if name == "resnet" else "head.weight"]
    head_bias = state["fc.bias" if name == "resnet" else "head.bias"]
    local_head = model_state["fc.weight" if name == "resnet" else "head.weight"]
    if (head_weight.shape != (1000, local_head.shape[1]) or
            head_bias.shape != (1000,)):
        raise RuntimeError(f"{name} official checkpoint has no 1000-class head")
    adaptations = []
    if name in {"deit", "vim"}:
        if "pos_embed" not in state or state["pos_embed"].shape != (1, 197, 192):
            raise RuntimeError("Expected original 224-pixel pretrained positional embeddings")
        state = dict(state)
        if model_state["pos_embed"].shape != state["pos_embed"].shape:
            state["pos_embed"] = interpolate_positions(
                state["pos_embed"], model.image_size, middle_cls=name == "vim")
            adaptations.append({"tensor": "pos_embed", "source_grid": [14, 14],
                                "target_grid": [model.image_size // 16] * 2,
                                "mode": "bicubic", "align_corners": False,
                                "cls": "middle" if name == "vim" else "first"})
    # The older torchvision V1 file predates BatchNorm's num_batches_tracked buffer.
    missing_counters = {key for key in model_state.keys() - state.keys()
                        if name == "resnet" and key.endswith(".num_batches_tracked")}
    body_keys = model_state.keys() - expected_head - missing_counters
    if (state.keys() - expected_head != body_keys or
            any(state[key].shape != model_state[key].shape for key in body_keys)):
        raise RuntimeError(f"{name} pretrained backbone mismatch")
    loaded = dict(state)
    loaded.update({key: model_state[key] for key in expected_head | missing_counters})
    model.load_state_dict(loaded, strict=True)
    return {"url": PRETRAINED_SOURCES[name]["url"], "sha256": file_sha256(path),
            "initialized_buffers": sorted(missing_counters), "adaptations": adaptations}


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)


def make_eval_transform(data):
    image_size = data["image_size"]
    ops = [transforms.Resize(round(image_size * 256 / 224)),
           transforms.CenterCrop(image_size), transforms.ToTensor()]
    if data["normalization"] is not None:
        ops.append(transforms.Normalize(**data["normalization"]))
    return transforms.Compose(ops)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def file_sha256(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def experiment_identity(resolved):
    # Runtime memory and file locations do not define the experiment.
    return {key: value for key, value in resolved.items()
            if key not in {"environment", "git_revision"}} | {
        "data": {key: value for key, value in resolved.get("data", {}).items()
                 if key not in {"data_dir", "download"}}}


def make_run_id(resolved):
    size = resolved.get("data", {}).get("image_size", 224)
    return (f"{resolved['model']}_{resolved.get('dataset', 'aid')}_r{size}_"
            f"seed{resolved['seed']}_{digest(experiment_identity(resolved))[:10]}")


def interpolate_positions(position, image_size, middle_cls=False):
    """Resize only the 14x14 patch grid, preserving the separate CLS position."""
    if image_size not in RESOLUTIONS:
        raise ValueError(f"Resolution must be one of {RESOLUTIONS}")
    if position.shape[1] != 197:
        raise ValueError("Expected a 14x14 source grid and one CLS token")
    index = 98 if middle_cls else 0
    cls = position[:, index:index + 1]
    patches = torch.cat((position[:, :index], position[:, index + 1:]), dim=1)
    grid = image_size // 16
    patches = torch.nn.functional.interpolate(
        patches.float().reshape(1, 14, 14, -1).permute(0, 3, 1, 2),
        size=(grid, grid), mode="bicubic", align_corners=False)
    patches = patches.permute(0, 2, 3, 1).reshape(1, grid * grid, -1).to(position.dtype)
    index = grid * grid // 2 if middle_cls else 0
    return torch.cat((patches[:, :index], cls, patches[:, index:]), dim=1)


def load_best_checkpoint(path, device):
    """Restore the selected model and validate its saved identity and structure."""
    path = Path(path).expanduser().resolve()
    if path.name != "best.pt":
        raise ValueError("Expected the selected best.pt checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    resolved = checkpoint["resolved"]
    run_id = checkpoint["run_id"]
    if (not isinstance(run_id, str) or
            not re.fullmatch(r"[A-Za-z0-9_]+", run_id) or
            run_id != make_run_id(resolved)):
        raise ValueError("Checkpoint run_id does not match its resolved configuration")
    model = build_model(resolved["model"], resolved["model_kwargs"])
    if parameter_count(model) != resolved["parameter_count"]:
        raise ValueError("Model parameter count differs from checkpoint")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint, path


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def save_checkpoint(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def atomic_copy(source, destination):
    """Replace a persistent weight only after a complete checksum-verified copy."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, staging)
    if file_sha256(staging) != file_sha256(source):
        raise IOError(f"Weight copy checksum mismatch: {destination}")
    os.replace(staging, destination)


def default_drive_root():
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_BACKEND_VERSION"):
        root = Path("/content/drive/MyDrive/SOTA")
        if not root.parent.is_dir():
            raise RuntimeError("Mount Google Drive at /content/drive before training")
        return root
    return None
