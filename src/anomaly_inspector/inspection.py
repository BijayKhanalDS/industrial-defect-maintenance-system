"""Inspecting a single image and drawing the heatmap overlay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .config import IMAGENET_MEAN, IMAGENET_STD
from .data import image_transform
from .patchcore import PatchCore


@dataclass
class InspectionResult:
    score: float
    threshold: float
    is_defective: bool          # score >= threshold
    decision: str               # OK / UNSURE / DEFECT (UNSURE = inside the review band)
    defect_area_pct: float      # share of pixels whose anomaly score exceeds the threshold
    anomaly_map: np.ndarray     # (H, W) float32
    image: np.ndarray           # (H, W, 3) uint8, the cropped input as the model saw it


def inspect_image(model: PatchCore, image: Image.Image) -> InspectionResult:
    if model.threshold is None:
        raise RuntimeError("Model has no threshold.")
    cfg = model.config
    tensor = image_transform(cfg.image_size, cfg.crop_size)(image.convert("RGB"))
    pred = model.predict(tensor.unsqueeze(0))
    amap = pred.anomaly_maps[0].numpy().astype(np.float32)
    score = float(pred.scores[0])
    return InspectionResult(
        score=score,
        threshold=float(model.threshold),
        is_defective=score >= model.threshold,
        decision=model.decide(score),
        defect_area_pct=float((amap >= model.threshold).mean() * 100),
        anomaly_map=amap,
        image=_denormalise(tensor),
    )


def _denormalise(tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (tensor * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _heat_colours(values: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to a blue -> yellow -> red ramp (uint8 RGB)."""
    stops = np.array([[0, 0, 128], [0, 128, 255], [255, 255, 0], [255, 64, 0], [200, 0, 0]],
                     dtype=np.float32)
    pos = values * (len(stops) - 1)
    lo = np.clip(np.floor(pos).astype(int), 0, len(stops) - 2)
    frac = (pos - lo)[..., None]
    return (stops[lo] * (1 - frac) + stops[lo + 1] * frac).astype(np.uint8)


def overlay(result: InspectionResult, alpha: float = 0.5) -> Image.Image:
    """Blend the heatmap over the image.

    The colour scale is fixed relative to the threshold (threshold = middle
    of the scale), so colours mean the same thing on every image instead of
    each image being stretched to its own min/max.
    """
    scaled = np.clip(result.anomaly_map / (2 * result.threshold), 0, 1)
    heat = _heat_colours(scaled).astype(np.float32)
    # Only tint areas that are at least somewhat unusual.
    weight = (alpha * np.clip(scaled * 2 - 0.4, 0, 1))[..., None]
    out = result.image.astype(np.float32) * (1 - weight) + heat * weight
    return Image.fromarray(out.astype(np.uint8))
