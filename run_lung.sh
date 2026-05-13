#!/bin/bash
set -e
cd /home/claudeuser/code
LOG=/home/claudeuser/code/runs/lung_training.log
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date) Starting Lung training ==="
for MODEL in unet unet3p ref_unet3p cbam_ref_unet3p; do
    echo ""
    echo "--- $MODEL ---"
    python train.py --model $MODEL --dataset lung --epochs 200 --seed 42
    echo "--- $MODEL DONE ---"
done
echo "=== $(date) All Lung training DONE ==="
