"""
Pre-resize ISIC images and masks to 256×256 and save as PNG.
Run once before training to eliminate per-epoch resizing overhead.
Output: /home/claudeuser/code/data_cache/isic2018/{images,masks}/
"""

import os
import glob
import numpy as np
import cv2
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

SRC_IMG = "/root/autodl-tmp/data/skin/ISIC_2018_Task_1/ISIC2018_Task1-2_Training_Input"
SRC_MASK = "/root/autodl-tmp/data/skin/ISIC_2018_Task_1/ISIC2018_Task1_Training_GroundTruth"
DST_ROOT = "/home/claudeuser/code/data_cache/isic2018"
SIZE = 256


def process_one(img_path):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    mask_path = os.path.join(SRC_MASK, f"{stem}_segmentation.png")
    if not os.path.exists(mask_path):
        return False

    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)

    cv2.imwrite(os.path.join(DST_ROOT, "images", f"{stem}.png"), img)
    cv2.imwrite(os.path.join(DST_ROOT, "masks", f"{stem}_segmentation.png"), mask)
    return True


if __name__ == "__main__":
    os.makedirs(os.path.join(DST_ROOT, "images"), exist_ok=True)
    os.makedirs(os.path.join(DST_ROOT, "masks"), exist_ok=True)

    img_files = sorted(glob.glob(os.path.join(SRC_IMG, "ISIC_*.jpg")))
    print(f"Processing {len(img_files)} images with 8 threads...")

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(tqdm(ex.map(process_one, img_files), total=len(img_files)))

    ok = sum(results)
    print(f"Done: {ok}/{len(img_files)} images cached at {DST_ROOT}")
