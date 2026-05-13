import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


def get_train_transforms(img_size: int = 256):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Normalize(mean=0.0, std=1.0),  # already [0,1] after /255
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 256):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=0.0, std=1.0),
        ToTensorV2(),
    ])
