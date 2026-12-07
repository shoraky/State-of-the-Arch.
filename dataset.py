"""AID image-folder datasets with reproducible stratified splits."""

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import ToTensor


# A verified rehost of the original AID images; the authors distribute via OneDrive/Baidu.
DATA_URL = "https://huggingface.co/datasets/isaaccorley/aid/resolve/main/AID.zip"
DATA_SHA256 = "79345ef1766e85f7b92cf556c809c4f32ff24228ae71aadf96780f74f48c26a4"
DATA_DIRNAME = "AID"
DATASETS = {"aid": "AID"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _check_layout(root, *, full=False):
    if not root.is_dir():
        raise RuntimeError(f"AID class folders with images were not found at {root}")
    classes = [path for path in root.iterdir() if path.is_dir()]
    counts = [sum(path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                  for path in folder.iterdir()) for folder in classes]
    if not classes or any(count == 0 for count in counts):
        raise RuntimeError(f"AID class folders with images were not found at {root}")
    if full and (len(classes) != 30 or sum(counts) != 10_000):
        raise RuntimeError(f"Incomplete AID at {root}: expected 30 classes and 10,000 images")


def download_aid(data_dir="data", url=DATA_URL, sha256=DATA_SHA256):
    """Download the checksum-verified AID rehost once, or reuse a local extraction."""
    data_dir = Path(data_dir).expanduser()
    target = data_dir / DATA_DIRNAME
    full = url == DATA_URL and sha256 == DATA_SHA256
    if target.exists():
        _check_layout(target, full=full)
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir) as temporary:
        archive_path = Path(temporary) / "AID.zip"
        digest = hashlib.sha256()
        print(f"[DATA] Downloading AID from {url}", flush=True)
        started = updated = time.monotonic()
        downloaded = 0
        with urlopen(url, timeout=120) as source, archive_path.open("wb") as output:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)
                if time.monotonic() - updated >= 10:
                    print(f"[DATA] Downloaded {downloaded / 2**20:.0f} MiB "
                          f"in {time.monotonic() - started:.0f}s", flush=True)
                    updated = time.monotonic()
        print(f"[DATA] Download complete: {downloaded / 2**20:.0f} MiB; verifying archive", flush=True)
        if digest.hexdigest() != sha256:
            raise RuntimeError("AID archive checksum mismatch; download was not extracted")

        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                parts = PurePosixPath(member.filename).parts
                if (not parts or parts[0] != DATA_DIRNAME or ".." in parts
                        or "\\" in member.filename or member.filename.startswith("/")):
                    raise RuntimeError(f"Unsafe archive entry: {member.filename}")
                if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                    raise RuntimeError(f"Archive contains a symlink: {member.filename}")
            print(f"[DATA] Extracting {len(archive.infolist())} archive entries", flush=True)
            updated = time.monotonic()
            for index, member in enumerate(archive.infolist(), 1):
                archive.extract(member, temporary)
                if time.monotonic() - updated >= 10:
                    print(f"[DATA] Extracted {index}/{len(archive.infolist())} entries", flush=True)
                    updated = time.monotonic()

        extracted = Path(temporary) / DATA_DIRNAME
        _check_layout(extracted, full=full)
        shutil.move(str(extracted), str(target))
    print(f"[DATA] AID ready: {target}", flush=True)
    return target


class ImageFolderDataset(Dataset):
    """Class-folder images with a deterministic alphabetical label mapping."""

    def __init__(self, root, transform=None):
        self.root = Path(root)
        _check_layout(self.root)
        self.transform = transform if transform is not None else ToTensor()
        self.classes = sorted(path.name for path in self.root.iterdir() if path.is_dir())
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.samples = []
        for name, label in self.class_to_idx.items():
            images = sorted(path for path in (self.root / name).iterdir()
                            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
            if not images:
                raise RuntimeError(f"Class {name!r} has no images")
            self.samples.extend((path, label) for path in images)
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), label


# Backward-compatible name used by the AID dataset tests and earlier scripts.
AID = ImageFolderDataset


def _stratified_counts(by_class, ratio, total):
    desired = round(total * ratio)
    counts = {label: math.floor(len(indices) * ratio)
              for label, indices in by_class.items()}
    remainder = desired - sum(counts.values())
    ranked = sorted(by_class, key=lambda label: (-(len(by_class[label]) * ratio % 1), label))
    for label in ranked[:remainder]:
        counts[label] += 1
    return counts


def stratified_split_indices(targets, seed=42):
    """Return disjoint, class-stratified 70/15/15 indices."""
    if not targets:
        raise ValueError("AID has no samples")
    by_class = defaultdict(list)
    for index, label in enumerate(targets):
        by_class[label].append(index)
    if any(len(indices) < 3 for indices in by_class.values()):
        raise ValueError("Each AID class needs at least three images")
    val_counts = _stratified_counts(by_class, 0.15, len(targets))
    test_counts = _stratified_counts(by_class, 0.15, len(targets))
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for label in sorted(by_class):
        indices = by_class[label][:]
        rng.shuffle(indices)
        val_count, test_count = val_counts[label], test_counts[label]
        if val_count < 1 or test_count < 1 or val_count + test_count >= len(indices):
            raise ValueError(f"Class {label!r} is too small for a stratified 70/15/15 split")
        splits["val"].extend(indices[:val_count])
        splits["test"].extend(indices[val_count:val_count + test_count])
        splits["train"].extend(indices[val_count + test_count:])
    return tuple(sorted(splits[name]) for name in ("train", "val", "test"))


def create_datasets(data_dir="data", split_seed=42,
                    train_transform=None, eval_transform=None, download=True,
                    dataset="aid"):
    """Return the fixed train, validation, and test subsets of AID."""
    if dataset != "aid":
        raise ValueError("Only the AID dataset is supported")
    print(f"[DATA] Preparing AID at {Path(data_dir).expanduser()} (split seed {split_seed})", flush=True)
    root = download_aid(data_dir) if download else Path(data_dir).expanduser() / DATA_DIRNAME
    print("[DATA] Indexing original class-folder images", flush=True)
    train_data = AID(root, train_transform)
    eval_data = AID(root, eval_transform)
    train_indices, val_indices, test_indices = stratified_split_indices(
        train_data.targets, split_seed)
    return {
        "train": Subset(train_data, train_indices),
        "val": Subset(eval_data, val_indices),
        "test": Subset(eval_data, test_indices),
    }


def split_manifest(datasets):
    """Hash original image contents with visible progress; paths define split membership."""
    reference = datasets["train"].dataset
    total = sum(len(part) for part in datasets.values())
    print(f"[DATA] Verifying image contents: 0/{total}", flush=True)
    updated, processed = time.monotonic(), 0
    splits = {}
    for name in ("train", "val", "test"):
        records = []
        current = datasets[name].dataset
        for index in datasets[name].indices:
            path = current.samples[index][0]
            records.append([path.relative_to(current.root.parent).as_posix(),
                            hashlib.sha256(path.read_bytes()).hexdigest()])
            processed += 1
            if time.monotonic() - updated >= 10:
                print(f"[DATA] Verifying image contents: {processed}/{total}", flush=True)
                updated = time.monotonic()
        splits[name] = records
    print(f"[DATA] Verified {total} images; split manifest ready", flush=True)
    return {"class_to_idx": reference.class_to_idx, "splits": splits}


def create_dataloaders(data_dir="data", batch_size=128,
                       split_seed=42, num_workers=2, train_transform=None,
                       eval_transform=None, download=True, shuffle_seed=None,
                       dataset="aid"):
    """Build loaders with shuffled training and deterministic evaluation order."""
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")
    datasets = create_datasets(data_dir, split_seed, train_transform,
                               eval_transform, download, dataset)
    generator = torch.Generator().manual_seed(
        split_seed if shuffle_seed is None else shuffle_seed)
    return {
        name: DataLoader(dataset, batch_size=batch_size, shuffle=name == "train",
                         num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                         generator=generator if name == "train" else None)
        for name, dataset in datasets.items()
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare a dataset and save its split manifest")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="aid")
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()
    datasets = create_datasets(args.data_dir, args.split_seed,
                               download=args.dataset == "aid", dataset=args.dataset)
    root = Path(args.data_dir).expanduser() / DATASETS[args.dataset]
    manifest = {"split_seed": args.split_seed, **split_manifest(datasets)}
    manifest_path = root / f"split_seed{args.split_seed}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Dataset: {root}")
    print("Samples:", {name: len(dataset) for name, dataset in datasets.items()})
    print(f"Split manifest: {manifest_path}")


if __name__ == "__main__":
    main()
