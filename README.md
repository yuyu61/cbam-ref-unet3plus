# CBAM + Ref-UNet 3+ for Medical Image Segmentation

Reproduction of **"A Medical Image Segmentation Method Based on Improved UNet 3+ Network"** (Yang Xu et al., *Diagnostics* 13(3):576, 2023, [DOI: 10.3390/diagnostics13030576](https://doi.org/10.3390/diagnostics13030576)).

## Overview

The paper makes two key contributions on top of the standard UNet 3+:

1. **Ref-UNet 3+** — prunes redundant full-scale skip connections between adjacent encoder layers, reducing parameters by ~18% (25.71M → 21.00M) with no accuracy loss.
2. **CBAM + Ref-UNet 3+** — inserts a [CBAM](https://arxiv.org/abs/1807.06521) attention module after each decoder convolution, adding only ~0.02M parameters (21.00M → 21.02M) while significantly improving Dice.

This repo implements all four models in the ablation study and reproduces results on **Lung CT** and **ISIC-2018** datasets.

## Results

### Ablation Study (single 8:1:1 split, seed=42)

**Lung CT**

| Model | DC | JS | ACC | SE | PRE |
|---|---|---|---|---|---|
| UNet | 0.9735 | 0.9483 | 0.9872 | 0.9603 | 0.9870 |
| UNet 3+ | 0.9737 | 0.9487 | 0.9873 | 0.9599 | 0.9880 |
| Ref-UNet 3+ | 0.9736 | 0.9485 | 0.9872 | 0.9609 | 0.9866 |
| **CBAM + Ref-UNet 3+** | **0.9740** | **0.9494** | **0.9875** | 0.9597 | **0.9887** |

**ISIC-2018**

| Model | DC | JS | ACC | SE | PRE |
|---|---|---|---|---|---|
| UNet | 0.8885 | 0.7993 | 0.9543 | 0.8688 | 0.9090 |
| UNet 3+ | 0.8897 | 0.8013 | 0.9541 | 0.8845 | 0.8950 |
| Ref-UNet 3+ | 0.8935 | 0.8075 | 0.9558 | 0.8854 | 0.9017 |
| **CBAM + Ref-UNet 3+** | **0.8996** | **0.8175** | **0.9578** | **0.9030** | 0.8962 |

CBAM contributes **+0.0061 DC** on ISIC-2018 (paper reports +0.0062).

### 5-Fold Cross Validation — CBAM + Ref-UNet 3+

| Dataset | DC | JS | ACC | SE | PRE |
|---|---|---|---|---|---|
| Lung CT | 0.9797 ± 0.0063 | 0.9603 ± 0.0122 | 0.9905 ± 0.0030 | 0.9752 ± 0.0135 | 0.9844 ± 0.0044 |
| ISIC-2018 | 0.9039 ± 0.0047 | 0.8247 ± 0.0078 | 0.9593 ± 0.0031 | 0.8935 ± 0.0062 | 0.9147 ± 0.0110 |

### Visualizations

**ISIC-2018** — Input / Ground Truth / Prediction

![ISIC-2018 visualization](runs/cbam_ref_unet3p_isic2018_seed42/visualization.png)

**Lung CT** — Input / Ground Truth / Prediction

![Lung visualization](runs/cbam_ref_unet3p_lung_seed42/visualization.png)

## Architecture

### CBAM (Convolutional Block Attention Module)

```
Input F  →  ChannelAttention  →  F'  →  SpatialAttention  →  F''

ChannelAttention:
  shared MLP(AvgPool(F)) + shared MLP(MaxPool(F))  →  sigmoid  →  scale F

SpatialAttention:
  cat(channel-avg, channel-max)  →  Conv2d(2,1,7×7)  →  sigmoid  →  scale F'
```

`reduction=16`, spatial kernel `7×7` (defaults from the original CBAM paper).

### Ref-UNet 3+

Pruned version of UNet 3+ that removes adjacent-layer redundancy. Each decoder node receives:

| Decoder | Inputs |
|---|---|
| X_de⁴ | X_en⁴ (same), ↑X_en⁵ (bottleneck), ↓X_en² (skip-2) |
| X_de³ | X_en³ (same), ↑X_de⁴, ↓X_en¹ (skip-2) |
| X_de² | X_en² (same), ↑X_de³ |
| X_de¹ | X_en¹ (same), ↑X_de², ↑X_de³ |

Each branch projected to 64 channels → concat → Conv3×3-BN-ReLU.

### CBAM + Ref-UNet 3+

Inserts `CBAM(64)` after each decoder Conv-BN-ReLU block.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.8, PyTorch 2.0.0+cu118, RTX 4090.

**Datasets:**
- Lung CT: [Kaggle — kmader/finding-lungs-in-ct-data](https://www.kaggle.com/datasets/kmader/finding-lungs-in-ct-data). Place under `data/lung/2d_images/` and `data/lung/2d_masks/`.
- ISIC-2018: [Kaggle — tschandl/isic2018-challenge-task1-data-segmentation](https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation). Place under `data/skin/ISIC_2018_Task_1/`.

**ISIC pre-processing** (resize to 256×256 once, saves to `data_cache/isic2018/`):
```bash
python preprocess_isic.py
```
Then update `configs/isic2018.yaml → data_root` to point at the cache directory.

## Training

```bash
# Single run (8:1:1 split)
python train.py --model cbam_ref_unet3p --dataset isic2018
python train.py --model cbam_ref_unet3p --dataset lung

# All four models (ablation)
bash run_isic.sh
bash run_lung.sh

# 5-fold CV for the final model
python kfold.py --dataset isic2018
python kfold.py --dataset lung
```

`--model` choices: `unet`, `unet3p`, `ref_unet3p`, `cbam_ref_unet3p`

Key hyperparameters (match the paper):

| | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 2e-4 |
| Weight decay | 1e-4 |
| Loss | Dice loss |
| Epochs | 200 |
| Batch size | 8 |
| Image size | 256×256 |
| Threshold | 0.5 |

## Evaluation

```bash
# Generate ablation table from all runs
python make_ablation_table.py

# Visualize predictions (5 test samples)
python visualize.py --run runs/cbam_ref_unet3p_isic2018_seed42 \
                    --model cbam_ref_unet3p --dataset isic2018
```

## Project Structure

```
├── models/
│   ├── cbam.py                # CBAM attention module
│   ├── unet.py                # Baseline UNet
│   ├── unet3plus.py           # UNet 3+ (full-scale skip connections)
│   ├── ref_unet3plus.py       # Ref-UNet 3+ (pruned)
│   └── cbam_ref_unet3plus.py  # CBAM + Ref-UNet 3+ (final model)
├── datasets/
│   ├── lung.py
│   └── isic2018.py
├── utils/
│   ├── losses.py              # Dice loss
│   ├── metrics.py             # DC, JS, ACC, SE, PRE, F1
│   └── transforms.py          # HFlip / VFlip / Rotate90 (p=0.5)
├── configs/
│   ├── lung.yaml
│   └── isic2018.yaml
├── train.py
├── eval.py
├── kfold.py
├── make_ablation_table.py
├── visualize.py
└── runs/                      # Metrics JSON + visualizations (checkpoints excluded)
```

## Reference

```bibtex
@article{xu2023medical,
  title   = {A Medical Image Segmentation Method Based on Improved UNet 3+ Network},
  author  = {Xu, Yang and others},
  journal = {Diagnostics},
  volume  = {13},
  number  = {3},
  pages   = {576},
  year    = {2023},
  doi     = {10.3390/diagnostics13030576}
}
```
