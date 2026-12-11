# State of the Arch: Transfer Learning on AID

This project compares three ImageNet-1K pretrained image classifiers after fine-tuning for 30-class scene classification on [AID](https://captain-whu.github.io/AID/).

| Model | Official pretrained checkpoint | Approximate parameters before replacing the classifier |
| --- | --- | ---: |
| ResNet-18 | Torchvision `ResNet18_Weights.IMAGENET1K_V1` | 11.7M |
| DeiT-Tiny | Official non-distilled `deit_tiny_patch16_224` | 5.7M |
| Vim-Tiny | Official standard `midclstok` ImageNet-1K checkpoint | 7.0M |

The study runs all three models on AID at 224x224, 384x384, and 592x592. Model sizes and original pretraining recipes differ, so results compare these specific pretrained backbones rather than parameter-matched architectures. The architecture definitions live in `models/`; the pretrained head is replaced with a 30-class classifier, and all backbone tensors must load from the documented official checkpoint.

## Recorded results

All nine experiments have published complete reports. Each result below uses seed 42, 30 fine-tuning epochs, and the checkpoint selected by validation Top-1.

| Model | Input | Validation Top-1 (%) | Test Top-1 (%) | Macro F1 (%) | Training (h) | T4 throughput (images/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 224 | 95.20 | 96.73 | 96.56 | 0.76 | 2391.7 |
| ResNet-18 | 384 | 96.40 | 96.73 | 96.43 | 1.07 | 860.1 |
| ResNet-18 | 592 | 97.00 | 97.07 | 96.87 | 1.88 | 349.8 |
| DeiT-Tiny | 224 | 95.73 | 96.00 | 95.80 | 0.88 | 2393.0 |
| DeiT-Tiny | 384 | 96.73 | 97.07 | 96.86 | 1.57 | 750.8 |
| DeiT-Tiny | 592 | 96.73 | 97.53 | 97.39 | 4.14 | 210.6 |
| Vim-Tiny | 224 | 96.47 | 96.40 | 96.18 | 1.04 | 423.4 |
| Vim-Tiny | 384 | 96.47 | 97.27 | 97.07 | 2.28 | 147.7 |
| Vim-Tiny | 592 | 96.40 | 96.73 | 96.61 | 6.55 | 63.3 |

Throughput uses FP16, batch 32, GPU-resident input to logits, 20 warm-up iterations and 100 measured forwards on Tesla T4. Training uses FP32; the reported time sums training and validation epoch time, excluding dataset preparation and recovery/final checkpoint writes. DeiT runs read images from mounted Drive, while ResNet/Vim runs used runtime disk; training times include that storage difference. These are single-seed observations on one fixed split, without estimates of variation across seeds.

The [CSV summary](artifacts/analysis/summary.csv), [analysis manifest](artifacts/analysis/analysis.json), and [overview figure](artifacts/analysis/overview.png) are generated with `python analysis.py` from the [published run reports](artifacts/runs/). Weights are not needed for aggregation; their contents cannot be reverified from JSON alone.

Recorded runtimes use PyTorch 2.10.0+cu130, CUDA 13.0, Torchvision 0.25.0+cu130, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0. Python differs: 3.13.16 for ResNet/DeiT and 3.13.18 for Vim. DeiT runs use source revision `b0527b1`; ResNet/Vim use `4d474bc`. Changes between these revisions affect preparation/progress reporting, notebook orchestration and tests; model definitions, optimization steps and benchmarking code are unchanged.

Batch-1 latency is retained in the CSV, but its cross-resolution ordering needs confirmation: ResNet-18 at 592 measured faster than at 384, and DeiT-Tiny at 592 measured faster than at 224. Repeat benchmarks from the existing saved weights on the same idle T4 before drawing latency scaling conclusions. GPU clocks and competing activity were not recorded, so the cause cannot be established from these reports.

## Data and evaluation protocol

- **AID:** 10,000 RGB images in 30 classes, originally 600 × 600. A deterministic stratified 70/15/15 train/validation/test split is created with seed 42.
- Inputs are resized/cropped directly from the original images to the experiment resolution (224x224, 384x384, or 592x592) with ImageNet normalization. The same model input and benchmark settings are used. The split manifest records filenames and content hashes. The test set is used only for final evaluation after validation-based checkpoint selection.

Place data under `data/` for local runs:

```text
data/AID/<class>/*
```

AID is downloaded and checksum-verified by the dataset script, or can be placed manually in the layout above. The data stays out of Git.

```bash
python dataset.py --dataset aid --data-dir data --split-seed 42
```

## Runtime setup

For a Linux x86_64 NVIDIA T4 runtime, install the pinned stack:

```bash
python setup.py
```

This installs the configured PyTorch/Torchvision/CUDA and Vim selective-scan dependencies. It does not guarantee compatibility with other GPUs or runtimes; the Colab notebook and project tests run a T4/Vim compatibility check before training. CPU development can use `python -m pip install -r requirements.txt`.

## Training and outputs

Run one model on AID:

```bash
python train.py --model resnet --dataset aid --resolution 224 --seed 42 --data-dir data
python train.py --model deit --dataset aid --resolution 384 --seed 42 --data-dir data
python train.py --model vim --dataset aid --resolution 592 --seed 42 --data-dir data
```

`resnet` now means the local ResNet-18 implementation. Each run writes `train.json` and its validation-selected `best.pt` under `artifacts/runs/<run_id>/`. Evaluation and T4 benchmarking write `evaluation.json` and `benchmark.json` to that same run directory:

```bash
python evaluate.py --checkpoint artifacts/runs/<run_id>/best.pt --data-dir data
python benchmark.py --checkpoint artifacts/runs/<run_id>/best.pt
python analysis.py
```

Local recovery checkpoints default to `artifacts/runs/<run_id>/last.pt`, alongside the corresponding run. Rerunning the same command automatically restores a compatible checkpoint; `--resume` additionally requires one to exist. Every initial state and completed epoch is saved atomically, including model, optimizer, scheduler, AMP scaler, CPU/CUDA/Python/NumPy and loader RNG states, history, and the selected best model. An interrupted epoch is replayed from its start. Recovery is deleted only after the selected final weight is saved and checksum-verified. Runtime versions must match for resume; environment provenance is retained across sessions. Optional `--checkpoints-dir` and `--weights-dir` override storage roots. All weights, recovery files, and tensor staging files are ignored by Git.

Run IDs include model, dataset, resolution, seed, and a configuration/source fingerprint, for example `vim_aid_r592_seed42_<hash>`. Training data paths and available GPU memory do not change experiment identity. Changed code, pretrained sources, splits, or training settings create independent runs. Existing completed runs are verified and reused; they are never overwritten.

## Colab and Drive

Open [the training notebook](notebooks/train.ipynb) on a T4 and run its setup cells. It provides nine independent experiment cells: three models at three resolutions on AID. Download original AID images to the runtime at `/content/data/` for local reads; store selected model weights and their run metadata in `MyDrive/SOTA/weights/`, and recovery checkpoints in `MyDrive/SOTA/checkpoints/`. AID is downloaded once per runtime without resizing the original files.

The notebook retains self-contained Drive checkpoints across Colab sessions and automatically resumes the matching incomplete run. It deletes them after successful training. It publishes JSON reports only when a `GITHUB_TOKEN` with repository Contents write access is configured. Model weights and temporary checkpoints are never pushed to GitHub.

## Artifacts and reproducibility

Each `train.json` records the resolved settings, dataset split fingerprint/counts, checkpoint provenance and hash, exact code revision, software/GPU environment, per-epoch metrics, timing and failures. `evaluation.json` contains held-out test Top-1/Top-5 and macro precision/recall/F1. `benchmark.json` records T4 forward latency, throughput and memory under the common benchmark config. `analysis.py` aggregates JSON reports without requiring weight downloads, grouping run artifacts by dataset and resolution and reports missing or incompatible model runs.

Run CPU checks with:

```bash
python -m unittest discover -s tests -v
```

Full Vim validation and official comparison benchmarking require the target T4 runtime.

## Resolution initialization and Vim kernels

Every resolution starts from the original 224-pixel ImageNet-1K checkpoint, not from another fine-tuned experiment. DeiT and Vim patch positional embeddings are interpolated from the original 14x14 grid with bicubic interpolation (`align_corners=False`). The CLS positional vector is excluded from interpolation and reinserted at index 0 for DeiT and `patch_count // 2` for Vim. The 592-pixel patch grid is 37x37; its Vim CLS index is 684. ResNet requires no positional interpolation. AID files are opened at their original resolution for each transform; there is no resized 224-pixel intermediate dataset.

CUDA Vim uses the official BiMamba-v2 no-output-projection fused inner functions in both directions, CUDA depthwise causal convolution, sequence-contiguous projection layouts, and Triton fused residual Add + RMSNorm with FP32 residuals. Backbone parameter names and shapes are preserved. The locally adapted autograd function comes from [Vim revision dd0358a](https://github.com/hustvl/Vim/blob/dd0358ad1e42701f22afbefa0717cc8825cf9f45/mamba-1p1p1/mamba_ssm/ops/selective_scan_interface.py); its adaptations use current AMP decorators and causal-conv1d wrapper APIs. CPU uses a differentiable reference implementation.

The pinned T4 stack additionally installs the matching official `causal-conv1d==1.7.0` wheel. `setup.py` runs CUDA forward/backward parity checks and pretrained Vim tests at all three resolutions, including FP16 inference. The Colab setup repeats these checks when reusing an installed stack. CPU test success does not establish T4 kernel compatibility: CUDA checks must pass on the actual runtime. No GPU timing or speedup is claimed before measuring it.

Keep the shared training budget, batch size/accumulation, precision, optimizer, transforms and split seed identical for compared experiments. Higher resolution increases memory use; there is no automatic model-specific batch or precision fallback. Benchmark uses the saved resolution and the same fixed GPU-resident input-to-logits boundary, precision, warm-up count and repetitions for every experiment.

Colab setup must complete before training cells can run. Preparation logs show downloading, extraction, image verification, pretrained initialization and checkpoint saving, with a heartbeat for long commands. Separate accounts can run different experiments concurrently: each account stores weights and recovery on its own Drive. Use the same source revision and configuration; JSON publishing needs repository write access for each account.

The observed Tesla T4 setup run passed the fused BiMamba forward/backward parity, fused Add + RMSNorm, and pretrained Vim tests at 224/384/592 (FP32 training forward/backward and FP16 inference) on Python 3.13.16, PyTorch 2.10.0+cu130, CUDA 13.0, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0. This validates those kernel checks on that runtime; it does not constitute completed training runs or measured throughput.

The notebook groups three independent resolution cells under each model heading. Training uses one dynamic tqdm bar per epoch, including training and validation batches and final metrics; subprocess output preserves carriage returns.
