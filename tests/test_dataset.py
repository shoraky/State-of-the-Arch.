import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from torchvision.transforms import ToTensor

from dataset import (AID, create_dataloaders, create_datasets, download_aid,
                     main, split_manifest, stratified_split_indices)


class AIDDataTest(unittest.TestCase):
    @staticmethod
    def make_archive(base, counts=(20, 20)):
        source = base / "source" / "AID"
        for name, count in zip(("Airport", "Beach"), counts):
            image_dir = source / name
            image_dir.mkdir(parents=True)
            for index in range(count):
                Image.new("L", (8, 8), index).save(image_dir / f"{name}_{index}.jpg")
        archive = base / "AID.zip"
        with zipfile.ZipFile(archive, "w") as output:
            for path in source.rglob("*"):
                if path.is_file():
                    output.write(path, path.relative_to(source.parent))
        return archive

    def test_download_split_labels_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            archive = self.make_archive(base)
            checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
            data_dir = base / "data"
            root = download_aid(data_dir, archive.as_uri(), checksum)
            self.assertEqual(download_aid(data_dir, archive.as_uri(), checksum), root)
            with self.assertRaisesRegex(RuntimeError, "expected 30 classes"):
                download_aid(data_dir)

            datasets = create_datasets(data_dir, split_seed=7, download=False)
            self.assertEqual({name: len(data) for name, data in datasets.items()},
                             {"train": 28, "val": 6, "test": 6})
            self.assertEqual(datasets["train"].dataset.class_to_idx,
                             {"Airport": 0, "Beach": 1})
            memberships = [set(data.indices) for data in datasets.values()]
            self.assertEqual(len(set.union(*memberships)), 40)
            self.assertTrue(all(not memberships[i] & memberships[j]
                                for i in range(3) for j in range(i + 1, 3)))
            for data in datasets.values():
                labels = [data.dataset.targets[index] for index in data.indices]
                self.assertEqual(labels.count(0), len(data) // 2)
                self.assertEqual(labels.count(1), len(data) // 2)
            self.assertEqual(datasets["train"][0][0].shape, (3, 8, 8))
            self.assertEqual(split_manifest(datasets),
                             split_manifest(create_datasets(data_dir, 7, download=False)))
            previous_manifest = split_manifest(datasets)
            changed = root / "Airport" / "Airport_0.jpg"
            Image.new("RGB", (8, 8), "red").save(changed)
            self.assertNotEqual(previous_manifest, split_manifest(datasets))
            self.assertNotEqual(datasets["train"].dataset,
                                datasets["val"].dataset)
            self.assertIs(datasets["val"].dataset, datasets["test"].dataset)
            self.assertIsInstance(datasets["train"].dataset.transform, ToTensor)
            transformed = create_datasets(
                data_dir, split_seed=7, download=False,
                train_transform=lambda image: "train",
                eval_transform=lambda image: "evaluation")
            self.assertEqual(transformed["train"][0][0], "train")
            self.assertEqual(transformed["val"][0][0], "evaluation")
            self.assertEqual(transformed["test"][0][0], "evaluation")

            loaders = create_dataloaders(data_dir, batch_size=2, split_seed=7,
                                         num_workers=0, download=False)
            images, labels = next(iter(loaders["test"]))
            self.assertEqual(tuple(images.shape), (2, 3, 8, 8))
            self.assertEqual(labels.numel(), 2)

            with patch("sys.argv", ["dataset.py", "--data-dir", str(data_dir),
                                    "--split-seed", "7"]), patch("dataset.download_aid", return_value=root):
                main()
            manifest = json.loads((root / "split_seed7.json").read_text())
            self.assertEqual(manifest["splits"], split_manifest(datasets)["splits"])

    def test_bad_checksum_and_unsafe_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            archive = self.make_archive(base)
            data_dir = base / "data"
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                download_aid(data_dir, archive.as_uri(), "wrong")
            self.assertFalse((data_dir / "AID").exists())

            unsafe = base / "unsafe.zip"
            with zipfile.ZipFile(unsafe, "w") as output:
                output.writestr("AID/../outside.txt", "bad")
            checksum = hashlib.sha256(unsafe.read_bytes()).hexdigest()
            with self.assertRaisesRegex(RuntimeError, "Unsafe archive entry"):
                download_aid(data_dir, unsafe.as_uri(), checksum)
            self.assertFalse((data_dir / "AID").exists())

    def test_split_exact_totals_and_seed(self):
        targets = [0] * 201 + [1] * 213 + [2] * 219
        first = stratified_split_indices(targets, seed=42)
        self.assertEqual(first, stratified_split_indices(targets, seed=42))
        self.assertNotEqual(first, stratified_split_indices(targets, seed=43))
        self.assertEqual(tuple(map(len, first)),
                         (len(targets) - 2 * round(len(targets) * 0.15),
                          round(len(targets) * 0.15),
                          round(len(targets) * 0.15)))
        self.assertEqual(len(set().union(*map(set, first))), len(targets))

    def test_missing_class_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "AID"
            (root / "Airport").mkdir(parents=True)
            (root / "Beach").mkdir()
            Image.new("RGB", (8, 8)).save(root / "Airport" / "one.jpg")
            with self.assertRaisesRegex(RuntimeError, "class folders with images"):
                AID(root)



if __name__ == "__main__":
    unittest.main()
