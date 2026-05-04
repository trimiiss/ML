"""
data_loader.py
--------------
Handles dataset loading, preprocessing, augmentation, and splitting.

Supports datasets structured as:
    data/raw/images/  → RGB images (.jpg or .png)
    data/raw/masks/   → Binary saliency masks (.png)

Image and mask filenames must share the same stem, e.g.:
    images/sun_001.jpg  ↔  masks/sun_001.png
"""

import os
import random
import numpy as np
from PIL import Image, ImageEnhance

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

from config import (
    DATA_RAW_IMG, DATA_RAW_MASK, IMG_SIZE,
    TRAIN_RATIO, VAL_RATIO, RANDOM_SEED,
    BATCH_SIZE, NUM_WORKERS
)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: pair images with their masks
# ─────────────────────────────────────────────────────────────────────────────
def _collect_pairs(img_dir: str, mask_dir: str):
    """Return sorted list of (image_path, mask_path) tuples."""
    img_exts  = {".jpg", ".jpeg", ".png", ".bmp"}
    mask_exts = {".png", ".jpg", ".jpeg"}

    img_files = {
        os.path.splitext(f)[0]: os.path.join(img_dir, f)
        for f in os.listdir(img_dir)
        if os.path.splitext(f)[1].lower() in img_exts
    }

    pairs = []
    for stem, img_path in sorted(img_files.items()):
        # Try every mask extension
        for ext in mask_exts:
            mask_path = os.path.join(mask_dir, stem + ext)
            if os.path.exists(mask_path):
                pairs.append((img_path, mask_path))
                break

    if not pairs:
        raise FileNotFoundError(
            f"No image-mask pairs found.\n"
            f"  img_dir  : {img_dir}\n"
            f"  mask_dir : {mask_dir}\n"
            "Make sure filenames share the same stem (e.g. img.jpg ↔ img.png)."
        )
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation helpers  (applied jointly to image + mask)
# ─────────────────────────────────────────────────────────────────────────────
class JointAugment:
    """Geometric augmentations applied identically to image and mask."""

    def __init__(self, size: int, train: bool = True):
        self.size  = size
        self.train = train

    def __call__(self, img: Image.Image, mask: Image.Image):
        # ── Resize ───────────────────────────────────────────────────────────
        img  = img.resize((self.size, self.size), Image.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.NEAREST)

        if not self.train:
            return img, mask

        # ── Random horizontal flip ────────────────────────────────────────────
        if random.random() > 0.5:
            img  = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        # ── Random vertical flip ─────────────────────────────────────────────
        if random.random() > 0.5:
            img  = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        # ── Random crop (80–100 % of image, then resize back) ─────────────────
        if random.random() > 0.4:
            crop_pct = random.uniform(0.80, 1.0)
            w, h     = img.size
            cw, ch   = int(w * crop_pct), int(h * crop_pct)
            left     = random.randint(0, w - cw)
            top      = random.randint(0, h - ch)
            img  = img.crop((left, top, left + cw, top + ch)).resize(
                       (self.size, self.size), Image.BILINEAR)
            mask = mask.crop((left, top, left + cw, top + ch)).resize(
                       (self.size, self.size), Image.NEAREST)

        # ── Brightness / contrast / saturation (image only) ──────────────────
        if random.random() > 0.4:
            factor = random.uniform(0.7, 1.3)
            img = ImageEnhance.Brightness(img).enhance(factor)

        if random.random() > 0.4:
            factor = random.uniform(0.8, 1.2)
            img = ImageEnhance.Contrast(img).enhance(factor)

        if random.random() > 0.4:
            factor = random.uniform(0.8, 1.2)
            img = ImageEnhance.Color(img).enhance(factor)

        return img, mask


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────────────────────
class SODDataset(Dataset):
    """
    Salient Object Detection dataset.

    Returns
    -------
    image : FloatTensor [3, H, W]  – normalised to [0, 1]
    mask  : FloatTensor [1, H, W]  – binary {0, 1}
    """

    # ImageNet-style normalisation (common choice even without pre-training)
    MEAN = [0.485, 0.456, 0.406]
    STD  = [0.229, 0.224, 0.225]

    def __init__(self, pairs: list, size: int, train: bool = True):
        self.pairs   = pairs
        self.augment = JointAugment(size=size, train=train)

        self.img_transform = transforms.Compose([
            transforms.ToTensor(),                          # [0,1] float
            transforms.Normalize(self.MEAN, self.STD),
        ])
        self.mask_transform = transforms.Compose([
            transforms.ToTensor(),                          # [0,1] float
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        img  = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")          # grayscale

        img, mask = self.augment(img, mask)

        image_tensor = self.img_transform(img)
        mask_tensor  = self.mask_transform(mask)

        # Binarise mask: any pixel > 0.5 → 1
        mask_tensor = (mask_tensor > 0.5).float()

        return image_tensor, mask_tensor


# ─────────────────────────────────────────────────────────────────────────────
# Public API: build_dataloaders
# ─────────────────────────────────────────────────────────────────────────────
def build_dataloaders(
    img_dir:   str  = DATA_RAW_IMG,
    mask_dir:  str  = DATA_RAW_MASK,
    img_size:  int  = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    seed:      int  = RANDOM_SEED,
):
    """
    Collect all image-mask pairs, split 70/15/15, and return
    (train_loader, val_loader, test_loader).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    pairs = _collect_pairs(img_dir, mask_dir)
    print(f"[data_loader] Total pairs found: {len(pairs)}")

    # ── Split ─────────────────────────────────────────────────────────────────
    val_test_ratio = 1.0 - TRAIN_RATIO
    train_pairs, temp_pairs = train_test_split(
        pairs, test_size=val_test_ratio, random_state=seed, shuffle=True
    )
    relative_test = TRAIN_RATIO / (1.0 - TRAIN_RATIO)          # rescale for 2nd split
    val_pairs, test_pairs = train_test_split(
        temp_pairs,
        test_size=0.5,          # split remaining equally → 15 / 15
        random_state=seed,
        shuffle=True,
    )

    print(f"[data_loader]  train={len(train_pairs)}  "
          f"val={len(val_pairs)}  test={len(test_pairs)}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = SODDataset(train_pairs, size=img_size, train=True)
    val_ds   = SODDataset(val_pairs,   size=img_size, train=False)
    test_ds  = SODDataset(test_pairs,  size=img_size, train=False)

    # ── Loaders ───────────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_loader, val_loader, test_loader = build_dataloaders()
    imgs, masks = next(iter(train_loader))
    print(f"Image batch : {imgs.shape}   dtype={imgs.dtype}")
    print(f"Mask  batch : {masks.shape}  dtype={masks.dtype}")
    print(f"Image range : [{imgs.min():.3f}, {imgs.max():.3f}]")
    print(f"Mask  unique: {masks.unique()}")
    print("data_loader.py — OK ✓")
