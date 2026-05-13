"""
Load a checkpoint and evaluate on the test set, printing all 6 metrics.
Usage:
  python eval.py --run runs/cbam_ref_unet3p_lung_seed42 --model cbam_ref_unet3p --dataset lung
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))

from datasets.lung import LungDataset, build_lung_splits
from datasets.isic2018 import ISIC2018Dataset, build_isic_splits
from models.unet import UNet
from models.unet3plus import UNet3Plus
from models.ref_unet3plus import RefUNet3Plus
from models.cbam_ref_unet3plus import CBAMRefUNet3Plus
from utils.metrics import Metrics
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
    parser.add_argument("--run", required=True, help="Run directory (contains best.pth)")
    parser.add_argument("--model", choices=list(MODEL_MAP), required=True)
    parser.add_argument("--dataset", choices=["lung", "isic2018"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg_path = os.path.join(os.path.dirname(__file__), "configs", f"{args.dataset}.yaml")
    with open(cfg_path) as f:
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

    te_ds = DS(te_imgs, te_masks, transform=get_val_transforms(cfg["img_size"]))
    te_loader = DataLoader(te_ds, batch_size=cfg["batch_size"], shuffle=False,
                           num_workers=4, pin_memory=True)

    model = MODEL_MAP[args.model](
        in_channels=cfg["in_channels"],
        encoder_channels=cfg["encoder_channels"],
        num_classes=cfg["num_classes"],
    ).to(device)

    ckpt = os.path.join(args.run, "best.pth")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    metrics = Metrics(cfg["threshold"])
    with torch.no_grad():
        for imgs, masks in te_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            metrics.update(preds, masks)

    result = metrics.compute()
    print(f"\n{'Metric':<8} {'Value':>8}")
    print("-" * 18)
    for k, v in result.items():
        print(f"{k:<8} {v:>8.4f}")

    out_path = os.path.join(args.run, "test_metrics.json")
    with open(out_path, "w") as f:
        json.dump({"model": args.model, "dataset": args.dataset, "seed": args.seed, **result}, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
