"""Shared fixtures: a tiny synthetic dataset in MVTec layout and a fast config.

Tests never download weights or the real dataset. "Good" images are a
repeating stripe texture with mild noise; "defective" ones get a bright
square stamped on top, with a matching ground-truth mask.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from anomaly_inspector.config import PatchCoreConfig

SIZE = 64


def _texture(rng: np.random.Generator) -> np.ndarray:
    x = np.arange(SIZE)
    stripes = (np.sin(x / 3.0)[None, :] * 40 + 110).repeat(SIZE, axis=0)
    img = np.stack([stripes, stripes * 0.9, stripes * 0.8], axis=-1)
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _defect(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y, x = rng.integers(8, SIZE - 24, size=2)
    img = img.copy()
    img[y:y + 16, x:x + 16] = (250, 240, 40)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[y:y + 16, x:x + 16] = 255
    return img, mask


@pytest.fixture(scope="session")
def dataset_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("mvtec")
    cat = root / "widget"
    rng = np.random.default_rng(0)
    for folder in ("train/good", "test/good", "test/stain", "ground_truth/stain"):
        (cat / folder).mkdir(parents=True)
    for i in range(20):
        Image.fromarray(_texture(rng)).save(cat / "train/good" / f"{i:03d}.png")
    for i in range(6):
        Image.fromarray(_texture(rng)).save(cat / "test/good" / f"{i:03d}.png")
    for i in range(6):
        img, mask = _defect(_texture(rng), rng)
        Image.fromarray(img).save(cat / "test/stain" / f"{i:03d}.png")
        Image.fromarray(mask).save(cat / "ground_truth/stain" / f"{i:03d}_mask.png")
    return root


@pytest.fixture(scope="session")
def tiny_config() -> PatchCoreConfig:
    torch.manual_seed(0)
    return PatchCoreConfig(
        backbone="resnet18", pretrained=False, image_size=SIZE, crop_size=SIZE,
        coreset_ratio=0.25, blur_sigma=1.0, validation_fraction=0.2,
    )


@pytest.fixture(scope="session")
def trained_model(dataset_root, tiny_config):
    from anomaly_inspector.pipeline import train_category

    torch.manual_seed(0)
    return train_category(dataset_root, "widget", tiny_config, batch_size=4, device="cpu")


@pytest.fixture
def make_image():
    def _make(defective: bool, seed: int = 123) -> Image.Image:
        rng = np.random.default_rng(seed)
        img = _texture(rng)
        if defective:
            img, _ = _defect(img, rng)
        return Image.fromarray(img)
    return _make
