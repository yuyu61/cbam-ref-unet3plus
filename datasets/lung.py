import os
import glob
import numpy as np
import cv2
from torch.utils.data import Dataset


class LungDataset(Dataset):
    """
    Lung CT segmentation dataset (Kaggle: kmader/finding-lungs-in-ct-data).
    Images and masks are .tif files matched by filename.
    """

    def __init__(self, image_paths, mask_paths, transform=None):
        assert len(image_paths) == len(mask_paths)
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        img = img.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        # albumentations expects HWC; grayscale needs explicit channel dim
        img_hwc = img[:, :, np.newaxis]
        mask_hwc = mask[:, :, np.newaxis]

        if self.transform:
            augmented = self.transform(image=img_hwc, mask=mask_hwc)
            img_hwc = augmented["image"]   # C,H,W tensor after ToTensorV2
            mask_hwc = augmented["mask"]   # H,W,C → need permute below

        # ToTensorV2: image → (C,H,W), mask → (H,W,C) — fix mask
        if hasattr(mask_hwc, "permute"):
            mask_hwc = mask_hwc.permute(2, 0, 1)  # (1,H,W)

        return img_hwc, mask_hwc


def build_lung_splits(data_root, val_ratio=0.1, test_ratio=0.1, seed=42):
    image_dir = os.path.join(data_root, "2d_images")
    mask_dir = os.path.join(data_root, "2d_masks")

    image_files = sorted(glob.glob(os.path.join(image_dir, "*.tif")))
    mask_files = []
    for img_path in image_files:
        name = os.path.basename(img_path)
        mask_path = os.path.join(mask_dir, name)
        assert os.path.exists(mask_path), f"Missing mask: {mask_path}"
        mask_files.append(mask_path)

    print(f"[Lung] Found {len(image_files)} image-mask pairs")

    rng = np.random.default_rng(seed)
    n = len(image_files)
    indices = rng.permutation(n)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))

    test_idx = indices[:n_test]
    val_idx = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]

    def sel(idx):
        imgs = [image_files[i] for i in idx]
        masks = [mask_files[i] for i in idx]
        return imgs, masks

    return sel(train_idx), sel(val_idx), sel(test_idx)
