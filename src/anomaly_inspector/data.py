"""Reading MVTec-AD style folders.

Expected layout for one category::

    <root>/<category>/train/good/*.png
    <root>/<category>/test/good/*.png
    <root>/<category>/test/<defect_type>/*.png
    <root>/<category>/ground_truth/<defect_type>/<name>_mask.png
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .config import IMAGENET_MEAN, IMAGENET_STD

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int  # 0 = good, 1 = defective
    defect_type: str
    mask_path: Path | None = None


def _images_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def train_samples(root: Path, category: str) -> list[Sample]:
    folder = Path(root) / category / "train" / "good"
    samples = [Sample(p, 0, "good") for p in _images_in(folder)]
    if not samples:
        raise FileNotFoundError(f"No training images found in {folder}")
    return samples


def test_samples(root: Path, category: str) -> list[Sample]:
    base = Path(root) / category
    test_dir = base / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"No test folder found at {test_dir}")
    samples: list[Sample] = []
    for defect_dir in sorted(d for d in test_dir.iterdir() if d.is_dir()):
        defect = defect_dir.name
        for img in _images_in(defect_dir):
            if defect == "good":
                samples.append(Sample(img, 0, defect))
            else:
                mask = base / "ground_truth" / defect / f"{img.stem}_mask.png"
                samples.append(Sample(img, 1, defect, mask if mask.exists() else None))
    return samples


def split_train_validation(
    samples: list[Sample], fraction: float, seed: int = 0, min_val: int = 3
) -> tuple[list[Sample], list[Sample]]:
    """Hold back some good images; they are used only to pick the threshold."""
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    n_val = max(min_val, round(len(shuffled) * fraction))
    n_val = min(n_val, len(shuffled) - 1)
    return shuffled[n_val:], shuffled[:n_val]


def image_transform(image_size: int, crop_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(crop_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def mask_transform(image_size: int, crop_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.NEAREST),
        T.CenterCrop(crop_size),
        T.ToTensor(),
    ])


class InspectionDataset(Dataset):
    """Returns (image, label, mask) with the mask all zeros for good images."""

    def __init__(self, samples: list[Sample], image_size: int, crop_size: int):
        self.samples = samples
        self.crop_size = crop_size
        self.img_tf = image_transform(image_size, crop_size)
        self.mask_tf = mask_transform(image_size, crop_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        image = self.img_tf(Image.open(s.path).convert("RGB"))
        if s.mask_path is not None:
            mask = (self.mask_tf(Image.open(s.mask_path).convert("L")) > 0.5).float()
        else:
            mask = torch.zeros(1, self.crop_size, self.crop_size)
        return image, s.label, mask
