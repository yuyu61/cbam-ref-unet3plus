"""
5-fold cross-validation for the final model (CBAM+Ref-UNet 3+).
Usage:
  python kfold.py --dataset lung
  python kfold.py --dataset isic2018
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(__file__))

from datasets.lung import LungDataset, build_lung_splits
from datasets.isic2018 import ISIC2018Dataset, build_isic_splits
from models.cbam_ref_unet3plus import CBAMRefUNet3Plus
from utils.losses import DiceLoss
from utils.metrics import Metrics
from utils.seed import set_seed
from utils.transforms import get_train_transforms, get_val_transforms
import yaml


def train_fold(model, tr_loader, va_loader, epochs, cfg, device):
    criterion = DiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best_dc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, masks in tr_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            criterion(model(imgs), masks).backward()
            optimizer.step()

        model.eval()
        m = Metrics(cfg["threshold"])
        with torch.no_grad():
            for imgs, masks in va_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                m.update(model(imgs), masks)
        dc = m.compute()["DC"]
        if dc > best_dc:
            best_dc = dc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0:
            print(f"  epoch {epoch}/{epochs} val DC={dc:.4f} best={best_dc:.4f}")

    return best_state, best_dc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["lung", "isic2018"], required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg_path = os.path.join(os.path.dirname(__file__), "configs", f"{args.dataset}.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    if args.out is None:
        args.out = os.path.join(os.path.dirname(__file__), "runs",
                                f"cbam_ref_unet3p_{args.dataset}_kfold")
    os.makedirs(args.out, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load all paths
    if args.dataset == "lung":
        import glob
        image_dir = os.path.join(cfg["data_root"], cfg["image_dir"])
        mask_dir = os.path.join(cfg["data_root"], cfg["mask_dir"])
        image_files = sorted(glob.glob(os.path.join(image_dir, "*.tif")))
        mask_files = [os.path.join(mask_dir, os.path.basename(p)) for p in image_files]
        DS = LungDataset
    else:
        import glob
        image_dir = os.path.join(cfg["data_root"], cfg["image_dir"])
        mask_dir = os.path.join(cfg["data_root"], cfg["mask_dir"])
        image_files = sorted(glob.glob(os.path.join(image_dir, "ISIC_*.jpg")))
        if not image_files:
            image_files = sorted(glob.glob(os.path.join(image_dir, "ISIC_*.png")))
        stem_fn = lambda p: os.path.splitext(os.path.basename(p))[0]
        mask_files = [os.path.join(mask_dir, f"{stem_fn(p)}_segmentation.png") for p in image_files]
        DS = ISIC2018Dataset

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    indices = np.arange(len(image_files))

    all_results = []
    tr_tf = get_train_transforms(cfg["img_size"])
    va_tf = get_val_transforms(cfg["img_size"])

    for fold, (tr_idx, va_idx) in enumerate(kf.split(indices)):
        print(f"\n{'='*50}")
        print(f"Fold {fold + 1}/{args.folds}  train={len(tr_idx)} val={len(va_idx)}")
        set_seed(fold)

        tr_imgs = [image_files[i] for i in tr_idx]
        tr_masks = [mask_files[i] for i in tr_idx]
        va_imgs = [image_files[i] for i in va_idx]
        va_masks = [mask_files[i] for i in va_idx]

        tr_ds = DS(tr_imgs, tr_masks, transform=tr_tf)
        va_ds = DS(va_imgs, va_masks, transform=va_tf)

        tr_loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True,
                               num_workers=4, pin_memory=True)
        va_loader = DataLoader(va_ds, batch_size=cfg["batch_size"], shuffle=False,
                               num_workers=4, pin_memory=True)

        model = CBAMRefUNet3Plus(
            in_channels=cfg["in_channels"],
            encoder_channels=cfg["encoder_channels"],
            num_classes=cfg["num_classes"],
        ).to(device)

        best_state, best_dc = train_fold(model, tr_loader, va_loader, args.epochs, cfg, device)

        # Evaluate on val set with best weights
        model.load_state_dict(best_state)
        model.eval()
        m = Metrics(cfg["threshold"])
        with torch.no_grad():
            for imgs, masks in va_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                m.update(model(imgs), masks)
        fold_result = m.compute()
        fold_result["fold"] = fold + 1
        all_results.append(fold_result)
        print(f"Fold {fold+1} result: {fold_result}")

        # Save fold checkpoint
        torch.save(best_state, os.path.join(args.out, f"fold{fold+1}_best.pth"))

    # Aggregate
    keys = [k for k in all_results[0] if k != "fold"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in all_results]
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals))

    print(f"\n{'='*50}")
    print(f"5-Fold Summary ({args.dataset}):")
    for k in keys:
        print(f"  {k}: {summary[f'{k}_mean']:.4f} ± {summary[f'{k}_std']:.4f}")

    with open(os.path.join(args.out, "kfold_results.json"), "w") as f:
        json.dump({"folds": all_results, "summary": summary, "dataset": args.dataset}, f, indent=2)


if __name__ == "__main__":
    main()
