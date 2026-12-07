# AID: CNN, Transformer, and SSM Transfer Learning Benchmark

This project compares three ImageNet-1K pretrained image classifiers after fine-tuning on the [Aerial Image Dataset (AID)](https://captain-whu.github.io/AID/): [ResNet-50](https://docs.pytorch.org/vision/main/models.html), [non-distilled DeiT-Tiny](https://github.com/facebookresearch/deit/blob/main/README_deit.md), and [Vim-Tiny](https://github.com/hustvl/Vim). The study reports accuracy and GPU efficiency on a single NVIDIA T4. No results are reported before the runs are completed and checked.

| Model | ImageNet-1K checkpoint | Approximate size |
| --- | --- | ---: |
| ResNet-50 | Torchvision `IMAGENET1K_V1` | 25.6M parameters |
| DeiT-Tiny | Official non-distilled `deit_tiny_patch16_224` | 5M parameters |
| Vim-Tiny | Official `midclstok` standard 76.1% checkpoint | 7M parameters |

The models have different sizes and original training recipes. The comparison therefore describes these **specific pretrained backbones**, rather than an architecture-only or parameter-matched ranking. New 30-class heads are initialized for AID; the pretrained backbones are loaded from the cited official weights.

Torchvision's older ResNet-50 V1 checkpoint does not store BatchNorm `num_batches_tracked` counters. These bookkeeping counters start at zero; all trainable backbone tensors must load exactly. The loader records this exception in each run.

## Dataset and protocol

AID contains 10,000 RGB aerial images, 30 scene classes, and 600 × 600 source images. This repository makes one deterministic, stratified **70% train / 15% validation / 15% test** split with seed 42. The original AID publication uses different random split protocols, so its published accuracies are not directly comparable to ours. Training uses the train split, checkpoint selection uses validation Top-1, and final evaluation uses the held-out test split. The split manifest and fingerprint are recorded with each run.

All three models use 224 × 224 inputs and ImageNet normalization. The shared baseline is 30 epochs, batch size 16, FP32, AdamW at `1e-4` with weight decay `0.01`, two warm-up epochs and cosine decay, and the same train/evaluation transforms. Exact resolved settings and versions are saved in `train.json`. Higher-resolution comparisons require a separately documented protocol and verified positional-embedding adaptation for DeiT and Vim; the AID source resolution is not the model input resolution.

## Setup

For a Linux x86_64 NVIDIA T4 runtime with Python 3.10–3.13, install the pinned CUDA environment:

```bash
python setup.py
```

`setup.py` installs PyTorch 2.10.0, Torchvision 0.25.0, CUDA 13.0, the matching `mamba-ssm` wheel, and the packages in [requirements.txt](requirements.txt). CPU development can start with `python -m pip install -r requirements.txt`. The installed runtime versions are recorded in the run metadata. The Vim CUDA path must be checked on the target T4 before full training.

Download and split AID:

```bash
python dataset.py --data-dir data --split-seed 42
```

The script fetches a checksum-verified [AID rehost](https://huggingface.co/datasets/isaaccorley/aid); the [authors' page](https://captain-whu.github.io/AID/) also provides OneDrive/Baidu downloads. It extracts to `data/AID/` and writes a split manifest there. A manually downloaded copy may be placed in `data/AID/<class>/*`, then used with `download: false` in the training config. AID images are not committed to Git.

## Run one model

```bash
python train.py --model resnet --seed 42 --data-dir data
python train.py --model deit --seed 42 --data-dir data
python train.py --model vim --seed 42 --data-dir data
```

Each invocation creates `artifacts/runs/<run_id>/train.json` and the validation-selected `best.pt`. Published weights use Git LFS, so install Git LFS before cloning or pulling checkpoints. It saves a temporary `last.pt` outside the repository for `--resume`, and deletes that temporary file after successful training. A full runtime reset can remove recovery state. The [Colab notebook](notebooks/train.ipynb) runs the same commands one model per cell and can publish completed run artifacts to the repository when given a `GITHUB_TOKEN` Colab secret with Contents write permission.

Evaluate and benchmark a selected run:

```bash
python evaluate.py --checkpoint artifacts/runs/<run_id>/best.pt --data-dir data
python benchmark.py --checkpoint artifacts/runs/<run_id>/best.pt
```

`evaluation.json` records held-out test loss, Top-1, Top-5, and macro precision/recall/F1. `benchmark.json` records T4 FP16 latency, throughput, peak inference memory, parameter count, and raw timing samples. Use the same benchmark config and an idle GPU for all models. Benchmark timing starts with a GPU-resident input and ends with GPU-resident logits; disk I/O, preprocessing, and device transfers are outside the timed region.

After all intended runs are complete:

```bash
python analysis.py
```

The analysis reads stored run records and writes a combined table, JSON report, and comparison plot under `artifacts/analysis/`. Missing, failed, or incompatible runs must be identified rather than silently omitted. Run CPU checks with `python -m unittest discover -s tests -v`; full T4 training and benchmarking require the target runtime.

## Sources and limitations

- AID: [Xia et al., IEEE TGRS 2017](https://captain-whu.github.io/AID/).
- ResNet weights: [Torchvision model documentation](https://docs.pytorch.org/vision/main/models.html).
- DeiT weights: [official DeiT repository](https://github.com/facebookresearch/deit/blob/main/README_deit.md).
- Vim weights and architecture: [official Vim repository](https://github.com/hustvl/Vim).
- Related evaluation study reviewed for reporting ideas: [CNN vs Transformer vs SSM Image Classifiers](https://github.com/mondrita/CNN-vs-Transformer-vs-SSM-Image-Classifiers). Its datasets, distilled models, and scores are separate from this benchmark.

The pretrained checkpoints may have different optimization histories, and one seed cannot establish statistical superiority. AID's split is project-defined and should be reproduced exactly when comparing the three runs. The size difference between ResNet-50 and the Tiny models must be shown alongside accuracy and efficiency.
