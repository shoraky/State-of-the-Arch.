# State of the Arch: Transfer Learning on AID

This project compares three ImageNet-1K pretrained image classifiers after fine-tuning for 30-class scene classification on [AID](https://captain-whu.github.io/AID/).

| Model | Official pretrained checkpoint | Approximate parameters before replacing the classifier |
| --- | --- | ---: |
| ResNet-18 | Torchvision `ResNet18_Weights.IMAGENET1K_V1` | 11.7M |
| DeiT-Tiny | Official non-distilled `deit_tiny_patch16_224` | 5.7M |
| Vim-Tiny | Official standard `midclstok` ImageNet-1K checkpoint | 7.0M |

The study runs all three models on AID at 224x224, 384x384, and 592x592. Model sizes and original pretraining recipes differ, so results compare these specific pretrained backbones rather than parameter-matched architectures. Each backbone uses a local PyTorch implementation with official pretrained weights and a 30-class classification head.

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

Trained weights are available on [Google Drive](https://drive.google.com/drive/folders/1DeeENxxdOtnmsDr-HNvZY76qJhXhVxMW). Each [run report](artifacts/runs/) records the checkpoint SHA-256, configuration, and environment.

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
- Batch-1 latency scaling needs confirmation: ResNet-18 at 592 measured faster than at 384, and DeiT-Tiny at 592 measured faster than at 224. GPU clocks and competing activity were not recorded, limiting conclusions about latency scaling across resolutions.
- The recorded stack uses PyTorch 2.10.0+cu130, Torchvision 0.25.0+cu130, CUDA 13.0, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0. Python is 3.13.16 for ResNet/DeiT and 3.13.18 for Vim.
- DeiT runs use source revision `b0527b1`; ResNet/Vim use `4d474bc`. Intervening changes affect preparation/progress reporting, notebook orchestration and tests; model definitions, optimization steps and benchmarking code are unchanged.

## Dataset and methodology

[AID](https://captain-whu.github.io/AID/) contains 10,000 aerial RGB images at 600 x 600 pixels across 30 scene categories. A fixed stratified split assigns 70% to training, 15% to validation, and 15% to testing.

All experiments use ImageNet normalization and transform the original images directly to the target resolution. Augmentation is restricted to training. Each model and resolution starts independently from its original ImageNet-1K checkpoint. DeiT and Vim patch positional embeddings use bicubic interpolation while preserving their front and middle CLS tokens, respectively.

Vim uses the official BiMamba-v2 computation with CUDA causal convolution and fused residual Add + RMSNorm. Architecture and pretrained-source details are available in [models/](models/); the adapted inner functions originate from [the official Vim implementation](https://github.com/hustvl/Vim/blob/dd0358ad1e42701f22afbefa0717cc8825cf9f45/mamba-1p1p1/mamba_ssm/ops/selective_scan_interface.py).

## Usage

### Google Colab

The [training notebook](notebooks/train.ipynb) provides independent experiments for each model and resolution on an NVIDIA T4. Selected weights are stored in `MyDrive/SOTA/weights/`, with persistent recovery checkpoints in `MyDrive/SOTA/checkpoints/`. GitHub publication is optional and contains JSON reports only; weights remain on Drive.

### Local training

The setup targets Linux x86_64 with an NVIDIA T4. Training settings are defined in [configs/train.yaml](configs/train.yaml).

```bash
python setup.py
python dataset.py --dataset aid --data-dir data --split-seed 42
python train.py --model resnet --dataset aid --resolution 224 --seed 42 --data-dir data
```

Model options are `resnet`, `deit`, and `vim`; supported resolutions are `224`, `384`, and `592`.

### Evaluation and analysis

```bash
python evaluate.py --checkpoint artifacts/runs/<run_id>/best.pt --data-dir data
python benchmark.py --checkpoint artifacts/runs/<run_id>/best.pt
python analysis.py
```

Completed experiments are organized under `artifacts/runs/<run_id>/`:

| File | Contents |
| --- | --- |
| `train.json` | Configuration, provenance, environment, training history, and timing |
| `evaluation.json` | Held-out test accuracy, precision, recall, and F1 |
| `benchmark.json` | Inference latency, throughput, and GPU memory measurements |
| `best.pt` | Weights selected by validation Top-1; excluded from Git |

Analysis aggregates the JSON reports into CSV metrics and PNG/SVG figures without loading model weights.

## References

- [AID: A Benchmark Data Set for Performance Evaluation of Aerial Scene Classification](https://captain-whu.github.io/AID/)
- [ResNet: Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [DeiT: Training Data-Efficient Image Transformers & Distillation through Attention](https://github.com/facebookresearch/deit)
- [Vim: Vision Mamba](https://github.com/hustvl/Vim)
