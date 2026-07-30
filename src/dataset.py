"""Dataset + dataloaders for Cats vs Dogs.

Expects the following layout (works for the Kaggle Microsoft "Cats and Dogs"
dataset once arranged, and for the synthetic data generator):

    data/raw/cat/*.jpg
    data/raw/dog/*.jpg

The dataset is split into train/val/test using the ratios in params.yaml.
Data augmentation (flips, rotation, colour jitter) is applied to the train set
only, for better generalisation.
"""
from __future__ import annotations

import os
import random
from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def _list_samples(raw_dir: str, class_names: List[str]) -> List[Tuple[str, int]]:
    """Return a list of (filepath, label) pairs."""
    samples: List[Tuple[str, int]] = []
    for label, cname in enumerate(class_names):
        cdir = os.path.join(raw_dir, cname)
        if not os.path.isdir(cdir):
            continue
        for fname in sorted(os.listdir(cdir)):
            if fname.lower().endswith(IMG_EXTENSIONS):
                samples.append((os.path.join(cdir, fname), label))
    return samples


def split_samples(samples, val_split, test_split, seed=42):
    """Deterministically split samples into (train, val, test)."""
    rng = random.Random(seed)
    shuffled = samples[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = int(n * test_split)
    n_val = int(n * val_split)
    test = shuffled[:n_test]
    val = shuffled[n_test:n_test + n_val]
    train = shuffled[n_test + n_val:]
    return train, val, test


def build_transforms(image_size: int, augment: bool):
    """Return a torchvision transform pipeline."""
    base = [transforms.Resize((image_size, image_size))]
    if augment:
        base += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    base += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(base)


class CatsDogsDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            # Corrupt image fallback (the Kaggle set has a few) -> black image.
            img = Image.new("RGB", (224, 224))
        return self.transform(img), label


def make_dataloaders(cfg) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Build train/val/test dataloaders from the params dict."""
    d = cfg["data"]
    t = cfg["train"]
    class_names = d["class_names"]

    samples = _list_samples(d["raw_dir"], class_names)
    if not samples:
        raise RuntimeError(
            f"No images found under {d['raw_dir']}/<class>/. "
            "Add the dataset or run scripts/generate_synthetic_data.py."
        )

    train_s, val_s, test_s = split_samples(
        samples, d["val_split"], d["test_split"], d["seed"]
    )

    train_tf = build_transforms(d["image_size"], t.get("augment", True))
    eval_tf = build_transforms(d["image_size"], augment=False)

    train_dl = DataLoader(CatsDogsDataset(train_s, train_tf),
                          batch_size=t["batch_size"], shuffle=True,
                          num_workers=t.get("num_workers", 0))
    val_dl = DataLoader(CatsDogsDataset(val_s, eval_tf),
                        batch_size=t["batch_size"], shuffle=False,
                        num_workers=t.get("num_workers", 0))
    test_dl = DataLoader(CatsDogsDataset(test_s, eval_tf),
                         batch_size=t["batch_size"], shuffle=False,
                         num_workers=t.get("num_workers", 0))
    return train_dl, val_dl, test_dl, class_names
