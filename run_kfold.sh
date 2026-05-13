#!/bin/bash
set -e
cd /home/claudeuser/code

echo "=== $(date) Phase 7: 5-fold CV started ==="

echo ""
echo "--- KFOLD lung ---"
python kfold.py --dataset lung
echo "--- KFOLD lung DONE ---"

echo ""
echo "--- KFOLD isic2018 ---"
python kfold.py --dataset isic2018
echo "--- KFOLD isic2018 DONE ---"

echo ""
echo "=== $(date) Phase 7 ALL DONE ==="
