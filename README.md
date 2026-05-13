# CBAM + Ref-UNet 3+ 医学图像分割

复现论文 **《A Medical Image Segmentation Method Based on Improved UNet 3+ Network》**（Yang Xu 等，*Diagnostics* 13(3):576，2023，[DOI: 10.3390/diagnostics13030576](https://doi.org/10.3390/diagnostics13030576)）。

## 论文核心贡献

在标准 UNet 3+ 基础上做了两项改进：

1. **Ref-UNet 3+**：剪枝相邻编码器层之间冗余的全尺度跳跃连接，参数量降低约 18%（25.71M → 21.00M），精度无损。
2. **CBAM + Ref-UNet 3+**：在每个解码器卷积块之后插入 [CBAM](https://arxiv.org/abs/1807.06521) 注意力模块，仅增加约 0.02M 参数（21.00M → 21.02M），Dice 系数显著提升。

本仓库实现了消融实验中全部四个模型，并在 **肺部 CT** 和 **ISIC-2018 皮肤病变** 数据集上复现了论文结果。

## 实验结果

### 消融实验（单次 8:1:1 划分，seed=42）

**肺部 CT**

| 模型 | DC | JS | ACC | SE | PRE |
|---|---|---|---|---|---|
| UNet | 0.9735 | 0.9483 | 0.9872 | 0.9603 | 0.9870 |
| UNet 3+ | 0.9737 | 0.9487 | 0.9873 | 0.9599 | 0.9880 |
| Ref-UNet 3+ | 0.9736 | 0.9485 | 0.9872 | 0.9609 | 0.9866 |
| **CBAM + Ref-UNet 3+** | **0.9740** | **0.9494** | **0.9875** | 0.9597 | **0.9887** |

**ISIC-2018 皮肤病变**

| 模型 | DC | JS | ACC | SE | PRE |
|---|---|---|---|---|---|
| UNet | 0.8885 | 0.7993 | 0.9543 | 0.8688 | 0.9090 |
| UNet 3+ | 0.8897 | 0.8013 | 0.9541 | 0.8845 | 0.8950 |
| Ref-UNet 3+ | 0.8935 | 0.8075 | 0.9558 | 0.8854 | 0.9017 |
| **CBAM + Ref-UNet 3+** | **0.8996** | **0.8175** | **0.9578** | **0.9030** | 0.8962 |

CBAM 在 ISIC-2018 上带来 **+0.0061 DC** 的提升（论文报告 +0.0062）。

### 5 折交叉验证——CBAM + Ref-UNet 3+

| 数据集 | DC | JS | ACC | SE | PRE |
|---|---|---|---|---|---|
| 肺部 CT | 0.9797 ± 0.0063 | 0.9603 ± 0.0122 | 0.9905 ± 0.0030 | 0.9752 ± 0.0135 | 0.9844 ± 0.0044 |
| ISIC-2018 | 0.9039 ± 0.0047 | 0.8247 ± 0.0078 | 0.9593 ± 0.0031 | 0.8935 ± 0.0062 | 0.9147 ± 0.0110 |

### 分割效果可视化

**ISIC-2018**——输入图像 / 真实标注 / 模型预测

![ISIC-2018 可视化](runs/cbam_ref_unet3p_isic2018_seed42/visualization.png)

**肺部 CT**——输入图像 / 真实标注 / 模型预测

![肺部 CT 可视化](runs/cbam_ref_unet3p_lung_seed42/visualization.png)

## 模型结构

### CBAM（卷积块注意力模块）

```
输入 F  →  通道注意力  →  F'  →  空间注意力  →  F''

通道注意力：
  共享 MLP(AvgPool(F)) + 共享 MLP(MaxPool(F))  →  sigmoid  →  对 F 加权

空间注意力：
  cat(通道均值, 通道最大值)  →  Conv2d(2, 1, 7×7)  →  sigmoid  →  对 F' 加权
```

压缩比 `reduction=16`，空间卷积核 `7×7`（均采用原论文默认值）。

### Ref-UNet 3+ 剪枝拓扑

每个解码器节点接收的输入：

| 解码器 | 输入路径 |
|---|---|
| X_de⁴ | X_en⁴（同层）、↑X_en⁵（瓶颈层上采样）、↓X_en²（跨两层下采样）|
| X_de³ | X_en³（同层）、↑X_de⁴、↓X_en¹（跨两层下采样）|
| X_de² | X_en²（同层）、↑X_de³ |
| X_de¹ | X_en¹（同层）、↑X_de²、↑X_de³ |

每条分支投影到 64 通道 → concat → Conv3×3-BN-ReLU。

### CBAM + Ref-UNet 3+

在每个解码器 Conv-BN-ReLU 块之后插入 `CBAM(64)`。

## 环境配置

```bash
pip install -r requirements.txt
```

测试环境：Python 3.8、PyTorch 2.0.0+cu118、RTX 4090。

**数据集下载：**
- 肺部 CT：[Kaggle — kmader/finding-lungs-in-ct-data](https://www.kaggle.com/datasets/kmader/finding-lungs-in-ct-data)，解压后放至 `data/lung/2d_images/` 和 `data/lung/2d_masks/`。
- ISIC-2018：[Kaggle — tschandl/isic2018-challenge-task1-data-segmentation](https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation)，解压后放至 `data/skin/ISIC_2018_Task_1/`。

**ISIC 预处理**（将原图批量 resize 至 256×256 并缓存，只需运行一次）：

```bash
python preprocess_isic.py
```

随后将 `configs/isic2018.yaml` 中的 `data_root` 指向缓存目录。

## 训练

```bash
# 单次训练（8:1:1 划分）
python train.py --model cbam_ref_unet3p --dataset isic2018
python train.py --model cbam_ref_unet3p --dataset lung

# 全部四个模型串行训练（消融实验）
bash run_isic.sh
bash run_lung.sh

# 最终模型 5 折交叉验证
python kfold.py --dataset isic2018
python kfold.py --dataset lung
```

`--model` 可选：`unet`、`unet3p`、`ref_unet3p`、`cbam_ref_unet3p`

关键超参数（与论文一致）：

| 参数 | 值 |
|---|---|
| 优化器 | Adam |
| 学习率 | 2e-4 |
| 权重衰减 | 1e-4 |
| 损失函数 | Dice Loss |
| 训练轮数 | 200 |
| Batch size | 8 |
| 图像尺寸 | 256×256 |
| 二值化阈值 | 0.5 |

## 评估与可视化

```bash
# 汇总所有模型结果，生成消融表格
python make_ablation_table.py

# 生成分割效果可视化（5 个测试样本）
python visualize.py --run runs/cbam_ref_unet3p_isic2018_seed42 \
                    --model cbam_ref_unet3p --dataset isic2018
```

## 目录结构

```
├── models/
│   ├── cbam.py                # CBAM 注意力模块
│   ├── unet.py                # 基线 UNet
│   ├── unet3plus.py           # UNet 3+（全尺度跳跃连接）
│   ├── ref_unet3plus.py       # Ref-UNet 3+（剪枝版）
│   └── cbam_ref_unet3plus.py  # CBAM + Ref-UNet 3+（最终模型）
├── datasets/
│   ├── lung.py
│   └── isic2018.py
├── utils/
│   ├── losses.py              # Dice Loss
│   ├── metrics.py             # DC、JS、ACC、SE、PRE、F1
│   └── transforms.py          # 水平翻转 / 垂直翻转 / 随机旋转 90°（p=0.5）
├── configs/
│   ├── lung.yaml
│   └── isic2018.yaml
├── train.py
├── eval.py
├── kfold.py
├── make_ablation_table.py
├── visualize.py
└── runs/                      # 各模型指标 JSON + 可视化图（checkpoint 不含）
```

## 引用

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
