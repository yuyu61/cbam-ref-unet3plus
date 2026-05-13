#!/bin/bash
set -e
cd /home/claudeuser/code
LOG=/home/claudeuser/code/runs/isic_training.log
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date) Starting ISIC-2018 training ==="
for MODEL in unet unet3p ref_unet3p cbam_ref_unet3p; do
    echo ""
    echo "--- $MODEL ---"
    python train.py --model $MODEL --dataset isic2018 --epochs 200 --seed 42
    echo "--- $MODEL DONE ---"
done
echo "=== $(date) All ISIC-2018 training DONE ==="
