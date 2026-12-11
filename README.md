# State of the Arch: Transfer Learning on AID

This project compares three ImageNet-1K pretrained image classifiers after fine-tuning for 30-class scene classification on [AID](https://captain-whu.github.io/AID/).

| Model | Official pretrained checkpoint | Approximate parameters before replacing the classifier |
| --- | --- | ---: |
| ResNet-18 | Torchvision `ResNet18_Weights.IMAGENET1K_V1` | 11.7M |
| DeiT-Tiny | Official non-distilled `deit_tiny_patch16_224` | 5.7M |
| Vim-Tiny | Official standard `midclstok` ImageNet-1K checkpoint | 7.0M |

The study runs all three models on AID at 224x224, 384x384, and 592x592. Model sizes and original pretraining recipes differ, so results compare these specific pretrained backbones rather than parameter-matched architectures. The architecture definitions live in `models/`; the pretrained head is replaced with a 30-class classifier, and all backbone tensors must load from the documented official checkpoint.

## Results

All nine experiments use AID's fixed 7,000 / 1,500 / 1,500 train/validation/test split, seed 42, and 30 epochs of full fine-tuning from the original ImageNet-1K checkpoint. The checkpoint is selected by validation Top-1; test metrics below use FP32 evaluation. Training uses FP32, batch 16, AdamW (learning rate `1e-4`, weight decay `0.01`), two warm-up epochs, cosine decay to `1e-6`, and gradient clipping at 1.0.

### Classification and trained weights

| Model | Input | Parameters (M) | Validation Top-1 (%) | Test Top-1 (%) | Macro F1 (%) | Trained weights |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ResNet-18 | 224 | 11.19 | 95.20 | 96.73 | 96.56 | [best.pt](https://drive.google.com/file/d/1nnumBQ9MqjXktlRdACQ1qLZRSUCOw_U9/view?usp=drivesdk) |
| ResNet-18 | 384 | 11.19 | 96.40 | 96.73 | 96.43 | [best.pt](https://drive.google.com/file/d/1uMnt7HwtkQly-8n3tlSFIAmMGWnvPSxv/view?usp=drivesdk) |
| ResNet-18 | 592 | 11.19 | 97.00 | 97.07 | 96.87 | [best.pt](https://drive.google.com/file/d/1gL8DQDD4J_dHBGCSfqfcWZ794KbV_jJB/view?usp=drivesdk) |
| DeiT-Tiny | 224 | 5.53 | 95.73 | 96.00 | 95.80 | [best.pt](https://drive.google.com/file/d/1gn7NbL-_CO_ljQQetqNQ5XXgWQI_gbW-/view?usp=drivesdk) |
| DeiT-Tiny | 384 | 5.60 | 96.73 | 97.07 | 96.86 | [best.pt](https://drive.google.com/file/d/175xYpwi_3eNJmQPlGdWlf8pnzST8XkQR/view?usp=drivesdk) |
| DeiT-Tiny | 592 | 5.76 | 96.73 | 97.53 | 97.39 | [best.pt](https://drive.google.com/file/d/1tgMtrDoG7T9u4rPbok2FFLtiyXAq-eez/view?usp=drivesdk) |
| Vim-Tiny | 224 | 6.96 | 96.47 | 96.40 | 96.18 | [best.pt](https://drive.google.com/file/d/1OUNRw9uOcfpKKODlRpflWq7Mtj5tBkrs/view?usp=drivesdk) |
| Vim-Tiny | 384 | 7.03 | 96.47 | 97.27 | 97.07 | [best.pt](https://drive.google.com/file/d/1bUcz5I2qvqnHvkfh_FTCD9usldpo2OuL/view?usp=drivesdk) |
| Vim-Tiny | 592 | 7.19 | 96.40 | 96.73 | 96.61 | [best.pt](https://drive.google.com/file/d/1CmRy7RSsIJ7PJtlUU9NQeh7xLv2Js1l8/view?usp=drivesdk) |

Weights are hosted in [Google Drive](https://drive.google.com/drive/folders/1DeeENxxdOtnmsDr-HNvZY76qJhXhVxMW), outside Git. Links point to the individual files in each matching run folder; downloading requires the owner's sharing permissions. Checkpoint SHA-256 values and exact parameter counts are recorded in each run's [train.json](artifacts/runs/). File presence and links were checked; checkpoint bytes were not downloaded or rehashed during report generation.

### NVIDIA T4 benchmark

**Boundary:** GPU-resident input to GPU-resident logits, excluding decoding, transforms, disk I/O and host-to-device transfers. **Precision:** FP16 autocast. **Measurement:** 20 warm-up forwards and 100 measured forwards; CUDA event timing. Latency is the median at batch 1; throughput is measured separately at batch 32 and is not the reciprocal of single-image latency. Memory is peak PyTorch allocated GPU memory at batch 1, not total device memory.

| Model | Input | Median latency (ms/image) ↓ | Throughput (images/s) ↑ | Peak allocated memory (MiB) ↓ | Training + validation (h) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 224 | 2.95 | 2391.7 | 79.7 | 0.76 |
| ResNet-18 | 384 | 5.02 | 860.1 | 85.2 | 1.07 |
| ResNet-18 | 592 | 3.64 | 349.8 | 103.8 | 1.88 |
| DeiT-Tiny | 224 | 5.83 | 2393.0 | 42.6 | 0.88 |
| DeiT-Tiny | 384 | 4.74 | 750.8 | 46.5 | 1.57 |
| DeiT-Tiny | 592 | 4.67 | 210.6 | 55.4 | 4.14 |
| Vim-Tiny | 224 | 35.66 | 423.4 | 47.7 | 1.04 |
| Vim-Tiny | 384 | 39.23 | 147.7 | 52.8 | 2.28 |
| Vim-Tiny | 592 | 46.51 | 63.3 | 64.2 | 6.55 |

Training time sums training and validation epoch time, excluding dataset preparation and checkpoint writes. DeiT read images from mounted Drive; ResNet/Vim used runtime disk. Storage and separate runtime sessions affect the interpretation of timing comparisons.

![AID classification accuracy, latency, throughput, training time and memory across resolutions](artifacts/analysis/overview.png)

[Vector overview (SVG)](artifacts/analysis/overview.svg) · [CSV metrics](artifacts/analysis/summary.csv) · [Analysis manifest](artifacts/analysis/analysis.json)

### Validation learning curves

The curves show raw validation Top-1 for each resolution. Markers identify the selected checkpoint; no smoothing or test-driven checkpoint selection is applied.

![Validation learning curves at 224, 384 and 592 pixels](artifacts/analysis/learning_curves.png)

[Vector learning curves (SVG)](artifacts/analysis/learning_curves.svg)

### Interpretation and reproducibility

- These are single-seed observations on one fixed split; there is no estimate of variability across seeds. Backbone sizes and pretraining recipes differ.
- The highest observed test Top-1 is 97.53% for DeiT-Tiny at 592. This is a descriptive result, not a claim of statistically significant superiority.
- Batch-1 latency scaling needs confirmation: ResNet-18 at 592 measured faster than at 384, and DeiT-Tiny at 592 measured faster than at 224. GPU clocks and competing activity were not recorded. Repeat inference benchmarks from the saved weights on the same idle T4 before drawing latency scaling conclusions.
- The recorded stack uses PyTorch 2.10.0+cu130, Torchvision 0.25.0+cu130, CUDA 13.0, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0. Python is 3.13.16 for ResNet/DeiT and 3.13.18 for Vim.
- DeiT runs use source revision `b0527b1`; ResNet/Vim use `4d474bc`. Intervening changes affect preparation/progress reporting, notebook orchestration and tests; model definitions, optimization steps and benchmarking code are unchanged.

Regenerate the CSV, JSON manifest, 300-DPI PNG figures and scalable SVG figures from all [run reports](artifacts/runs/) without downloading weights:

```bash
python analysis.py
```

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
