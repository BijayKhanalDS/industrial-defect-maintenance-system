"""Patch features from a frozen, pretrained CNN.

For every image we take feature maps from a few intermediate layers, smooth
each one over a small neighbourhood (so every patch "sees" a bit of context),
bring them to the same spatial size and stack them along the channel axis.
Each spatial position of the result is one patch descriptor.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor

from .config import PatchCoreConfig


def _build_backbone(name: str, pretrained: bool, seed: int) -> nn.Module:
    try:
        if pretrained:
            return models.get_model(name, weights="DEFAULT")
        # Without pretrained weights, seed the random init so a saved model
        # rebuilds the exact same network when it is loaded again.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return models.get_model(name, weights=None)
    except ValueError as exc:
        raise ValueError(f"Unknown torchvision backbone: {name!r}") from exc


class PatchFeatureExtractor(nn.Module):
    def __init__(self, config: PatchCoreConfig):
        super().__init__()
        backbone = _build_backbone(config.backbone, config.pretrained, config.seed)
        self.body = create_feature_extractor(
            backbone, return_nodes={layer: layer for layer in config.layers}
        )
        self.layers = list(config.layers)
        self.neighbourhood = config.patch_neighbourhood
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images (B, 3, H, W) -> patch features (B, C, h, w)."""
        maps = self.body(images)
        k = self.neighbourhood
        pooled = [
            F.avg_pool2d(maps[name], kernel_size=k, stride=1, padding=k // 2)
            for name in self.layers
        ]
        target = pooled[0].shape[-2:]
        resized = [
            m if m.shape[-2:] == target
            else F.interpolate(m, size=target, mode="bilinear", align_corners=False)
            for m in pooled
        ]
        return torch.cat(resized, dim=1)
