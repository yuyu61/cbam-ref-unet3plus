"""
Single-run training entry point.
Usage:
  python train.py --model cbam_ref_unet3p --dataset lung --epochs 200
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))

from datasets.lung import LungDataset, build_lung_splits
from datasets.isic2018 import ISIC2018Dataset, build_isic_splits
from models.unet import UNet
from models.unet3plus import UNet3Plus
from models.ref_unet3plus import RefUNet3Plus
from models.cbam_ref_unet3plus import CBAMRefUNet3Plus
from utils.losses import DiceLoss
from utils.metrics import Metrics
from utils.seed import set_seed
from utils.transforms import get_train_transforms, get_val_transforms
import yaml


MODEL_MAP = {
    "unet": UNet,
    "unet3p": UNet3Plus,
    "ref_unet3p": RefUNet3Plus,
    "cbam_ref_unet3p": CBAMRefUNet3Plus,
}


def build_loaders(cfg, seed, train_indices=None, val_indices=None, test_indices=None):
    """Build DataLoaders. If split indices provided, use them (for k-fold)."""
    img_size = cfg["img_size"]
    bs = cfg["batch_size"]
    dataset_name = cfg["dataset"]

    if dataset_name == "lung":
        (tr_imgs, tr_masks), (va_imgs, va_masks), (te_imgs, te_masks) = build_lung_splits(
            cfg["data_root"], cfg["val_ratio"], cfg["test_ratio"], seed
        )
        DS = LungDataset
    else:
        (tr_imgs, tr_masks), (va_imgs, va_masks), (te_imgs, te_masks) = build_isic_splits(
            cfg["data_root"], cfg["val_ratio"], cfg["test_ratio"], seed
        )
        DS = ISIC2018Dataset

    tr_tf = get_train_transforms(img_size)
    va_tf = get_val_transforms(img_size)

    tr_ds = DS(tr_imgs, tr_masks, transform=tr_tf)
    va_ds = DS(va_imgs, va_masks, transform=va_tf)
    te_ds = DS(te_imgs, te_masks, transform=va_tf)

    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True,
                           num_workers=8, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False,
                           num_workers=8, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=bs, shuffle=False,
                           num_workers=8, pin_memory=True)
    return tr_loader, va_loader, te_loader


def build_model(cfg, model_name):
    cls = MODEL_MAP[model_name]
    return cls(
        in_channels=cfg["in_channels"],
        encoder_channels=cfg["encoder_channels"],
        num_classes=cfg["num_classes"],
    )


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    metrics = Metrics(threshold)
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        metrics.update(preds, masks)
    return metrics.compute()


def train_one_run(args, cfg, out_dir):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)

    tr_loader, va_loader, te_loader = build_loaders(cfg, args.seed)
    model = build_model(cfg, args.model).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.model}] params: {n_params:.2f}M  device: {device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = DiceLoss()
    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb"))

    best_dc = 0.0
    ckpt_path = os.path.join(out_dir, "best.pth")

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        model.train()
        train_loss_sum = torch.zeros(1, device=device)
        for imgs, masks in tr_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                train_loss_sum += loss * imgs.size(0)
        train_loss = (train_loss_sum / len(tr_loader.dataset)).item()

        # ── Validate ──
        val_m = evaluate(model, va_loader, device, cfg["threshold"])
        dc, js = val_m["DC"], val_m["JS"]

        if dc > best_dc:
            best_dc = dc
            torch.save(model.state_dict(), ckpt_path)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("DC/val", dc, epoch)
        writer.add_scalar("JS/val", js, epoch)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{args.epochs} | loss {train_loss:.4f} | "
                  f"val DC {dc:.4f} | val IoU {js:.4f} | best DC {best_dc:.4f}")

    # ── Test ──
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_m = evaluate(model, te_loader, device, cfg["threshold"])
    print(f"\n[TEST] {test_m}")

    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump({"model": args.model, "dataset": args.dataset,
                   "seed": args.seed, **test_m}, f, indent=2)

    writer.close()
    return test_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_MAP), required=True)
    parser.add_argument("--dataset", choices=["lung", "isic2018"], required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg_path = os.path.join(os.path.dirname(__file__), "configs", f"{args.dataset}.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    cfg["epochs"] = args.epochs

    if args.out is None:
        args.out = os.path.join(os.path.dirname(__file__), "runs",
                                f"{args.model}_{args.dataset}_seed{args.seed}")

    train_one_run(args, cfg, args.out)


if __name__ == "__main__":
    main()
