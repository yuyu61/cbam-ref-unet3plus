"""
Reads all runs/*/test_metrics.json and prints a Markdown ablation table.
Usage:
  python make_ablation_table.py
"""

import json
import os
import sys
from pathlib import Path


MODEL_ORDER = ["unet", "unet3p", "ref_unet3p", "cbam_ref_unet3p"]
MODEL_NAMES = {
    "unet": "UNet",
    "unet3p": "UNet 3+",
    "ref_unet3p": "Ref-UNet 3+",
    "cbam_ref_unet3p": "CBAM+Ref-UNet 3+",
}
DATASETS = ["lung", "isic2018"]
METRICS = ["DC", "JS", "ACC", "SE", "PRE", "F1"]


def load_results(runs_dir):
    results = {}
    for json_path in sorted(Path(runs_dir).rglob("test_metrics.json")):
        with open(json_path) as f:
            d = json.load(f)
        key = (d.get("model"), d.get("dataset"))
        results[key] = d
    return results


def make_table(results, dataset):
    lines = [f"### {dataset.upper()} Dataset\n"]
    header = "| Model | " + " | ".join(METRICS) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(METRICS)) + " |"
    lines.append(header)
    lines.append(sep)
    for m in MODEL_ORDER:
        key = (m, dataset)
        if key not in results:
            row = f"| {MODEL_NAMES[m]} | " + " | ".join(["-"] * len(METRICS)) + " |"
        else:
            d = results[key]
            vals = [f"{d.get(k, 0):.4f}" for k in METRICS]
            row = f"| {MODEL_NAMES[m]} | " + " | ".join(vals) + " |"
        lines.append(row)
    return "\n".join(lines)


def main():
    runs_dir = os.path.join(os.path.dirname(__file__), "runs")
    results = load_results(runs_dir)

    if not results:
        print("No test_metrics.json found under runs/. Run training first.")
        sys.exit(1)

    print("# Ablation Study Results\n")
    for ds in DATASETS:
        print(make_table(results, ds))
        print()

    # Also print kfold if available
    for kf_path in sorted(Path(runs_dir).rglob("kfold_results.json")):
        with open(kf_path) as f:
            kf = json.load(f)
        ds = kf.get("dataset", "?")
        s = kf.get("summary", {})
        print(f"### CBAM+Ref-UNet 3+ 5-Fold ({ds.upper()})\n")
        print("| Metric | Mean | Std |")
        print("| --- | --- | --- |")
        for metric in METRICS:
            mean = s.get(f"{metric}_mean", 0)
            std = s.get(f"{metric}_std", 0)
            print(f"| {metric} | {mean:.4f} | {std:.4f} |")
        print()


if __name__ == "__main__":
    main()
