"""
Generate input/GT/pred triplet visualizations for 5 test samples.
Usage:
  python visualize.py --run runs/cbam_ref_unet3p_lung_seed42 --model cbam_ref_unet3p --dataset lung
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))

from datasets.lung import LungDataset, build_lung_splits
from datasets.isic2018 import ISIC2018Dataset, build_isic_splits
from models.unet import UNet
from models.unet3plus import UNet3Plus
from models.ref_unet3plus import RefUNet3Plus
from models.cbam_ref_unet3plus import CBAMRefUNet3Plus
from utils.transforms import get_val_transforms
import yaml

MODEL_MAP = {
    "unet": UNet,
    "unet3p": UNet3Plus,
    "ref_unet3p": RefUNet3Plus,
    "cbam_ref_unet3p": CBAMRefUNet3Plus,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", choices=list(MODEL_MAP), required=True)
    parser.add_argument("--dataset", choices=["lung", "isic2018"], required=True)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg_path = os.path.join(os.path.dirname(__file__), "configs", f"{args.dataset}.yaml")
    with open(cfg_path) as f:
        import yaml
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dataset == "lung":
        _, _, (te_imgs, te_masks) = build_lung_splits(
            cfg["data_root"], cfg["val_ratio"], cfg["test_ratio"], args.seed)
        DS = LungDataset
    else:
        _, _, (te_imgs, te_masks) = build_isic_splits(
            cfg["data_root"], cfg["val_ratio"], cfg["test_ratio"], args.seed)
        DS = ISIC2018Dataset

    te_ds = DS(te_imgs[:args.n], te_masks[:args.n], transform=get_val_transforms(cfg["img_size"]))
    loader = DataLoader(te_ds, batch_size=1, shuffle=False)

    model = MODEL_MAP[args.model](
        in_channels=cfg["in_channels"],
        encoder_channels=cfg["encoder_channels"],
        num_classes=cfg["num_classes"],
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(args.run, "best.pth"), map_location=device))
    model.eval()

    fig, axes = plt.subplots(args.n, 3, figsize=(12, 4 * args.n))
    if args.n == 1:
        axes = axes[np.newaxis]

    with torch.no_grad():
        for i, (img, mask) in enumerate(loader):
            pred = model(img.to(device)).cpu().squeeze().numpy()
            img_np = img.squeeze().numpy()
            mask_np = mask.squeeze().numpy()

            if img_np.ndim == 3:
                img_np = img_np.transpose(1, 2, 0)  # CHW → HWC for RGB
                # Dataset /255 + albumentations Normalize /255 = values in [0, 1/255].
                # Multiply back by 255 to restore [0, 1] for matplotlib RGB display.
                img_np = np.clip(img_np * 255.0, 0.0, 1.0)

            axes[i, 0].imshow(img_np, cmap="gray" if img_np.ndim == 2 else None)
            axes[i, 0].set_title("Input")
            axes[i, 0].axis("off")

            axes[i, 1].imshow(mask_np, cmap="gray")
            axes[i, 1].set_title("Ground Truth")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
            axes[i, 2].set_title(f"Pred (thr=0.5)")
            axes[i, 2].axis("off")

    plt.tight_layout()
    out_path = os.path.join(args.run, "visualization.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
