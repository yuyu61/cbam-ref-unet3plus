#!/bin/bash
set -e
cd /home/claudeuser/code

echo "=== $(date) Restarting ISIC-2018 (ref_unet3p + cbam_ref_unet3p) ==="
for MODEL in ref_unet3p cbam_ref_unet3p; do
    echo ""
    echo "--- $MODEL ---"
    python train.py --model $MODEL --dataset isic2018 --epochs 200 --seed 42
    echo "--- $MODEL DONE ---"
done
echo "=== $(date) All remaining ISIC-2018 training DONE ==="
