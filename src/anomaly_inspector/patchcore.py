"""PatchCore anomaly detection.

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly
Detection", CVPR 2022 (https://arxiv.org/abs/2106.08265).

Idea in three steps:
1. Fit: collect patch features from defect-free images, then keep a small,
   representative subset of them (the memory bank) using greedy coreset
   sampling.
2. Score: for each patch of a new image, find the distance to its nearest
   neighbour in the memory bank. Patches unlike anything seen in good
   images get large distances.
3. Report: the per-patch distances form the anomaly map; the largest one is
   the image's anomaly score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms.functional import gaussian_blur

from .config import PatchCoreConfig
from .features import PatchFeatureExtractor

MODEL_FORMAT_VERSION = 1


def greedy_coreset(features: torch.Tensor, n_select: int, projection_dim: int = 128,
                   seed: int = 0) -> torch.Tensor:
    """Pick `n_select` rows that cover the feature space well.

    Iteratively adds the point that is farthest from everything chosen so far
    (k-center greedy). A random projection to `projection_dim` dimensions keeps
    the distance computations cheap while roughly preserving distances
    (Johnson-Lindenstrauss). Returns the indices of the chosen rows.
    """
    n_total = features.shape[0]
    if n_select >= n_total:
        return torch.arange(n_total, device=features.device)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = features
    if features.shape[1] > projection_dim:
        proj = torch.randn(features.shape[1], projection_dim, generator=gen)
        z = features @ (proj.to(features) / math.sqrt(projection_dim))

    start = int(torch.randint(n_total, (1,), generator=gen))
    chosen = [start]
    min_dist = torch.linalg.norm(z - z[start], dim=1)
    for _ in range(n_select - 1):
        nxt = int(torch.argmax(min_dist))
        chosen.append(nxt)
        min_dist = torch.minimum(min_dist, torch.linalg.norm(z - z[nxt], dim=1))
    return torch.tensor(chosen, device=features.device)


def nearest_distances(queries: torch.Tensor, memory: torch.Tensor,
                      chunk: int = 4096) -> torch.Tensor:
    """Euclidean distance from each query row to its closest memory row."""
    out = []
    for start in range(0, queries.shape[0], chunk):
        d = torch.cdist(queries[start:start + chunk], memory)
        out.append(d.min(dim=1).values)
    return torch.cat(out)


@dataclass
class Prediction:
    scores: torch.Tensor        # (B,) image-level anomaly scores
    anomaly_maps: torch.Tensor  # (B, H, W) pixel-level scores at crop size


class PatchCore:
    def __init__(self, config: PatchCoreConfig | None = None, device: str | None = None):
        self.config = config or PatchCoreConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.extractor = PatchFeatureExtractor(self.config).to(self.device)
        self.memory_bank: torch.Tensor | None = None
        self.threshold: float | None = None
        # Spread of scores on held-out good images; sets the review band width.
        self.normal_score_std: float = 0.0
        # Scores of the held-out good images, kept so recalibration can still
        # see what "normal" looks like.
        self.normal_scores: list[float] = []
        # Band half-width in units of normal_score_std. Starts from the config
        # and is adjusted from inspectors' reviews (see feedback.py).
        self.band_k: float = self.config.review_band_std
        # Decision settings version: 0 = from training, +1 per recalibration.
        self.version: int = 0
        self.category: str | None = None

    # ------------------------------------------------------------------ fit
    def _embed(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        feats = self.extractor(images.to(self.device))           # (B, C, h, w)
        b, c, h, w = feats.shape
        return feats.permute(0, 2, 3, 1).reshape(b * h * w, c), (h, w)

    def fit(self, loader: DataLoader) -> "PatchCore":
        patches = [self._embed(images)[0] for images, *_ in loader]
        all_patches = torch.cat(patches)
        n_keep = max(1, int(all_patches.shape[0] * self.config.coreset_ratio))
        idx = greedy_coreset(all_patches, n_keep, self.config.coreset_projection_dim,
                             self.config.seed)
        self.memory_bank = all_patches[idx].contiguous()
        return self

    def calibrate_threshold(self, loader: DataLoader) -> float:
        """Set the decision threshold from held-out defect-free images."""
        scores = torch.cat([self.predict(images).scores for images, *_ in loader])
        std = scores.std(unbiased=True) if scores.numel() > 1 else torch.tensor(0.0)
        self.threshold = float(scores.mean() + self.config.threshold_std_factor * std)
        self.normal_score_std = float(std)
        self.normal_scores = [float(v) for v in scores]
        return self.threshold

    @property
    def review_band(self) -> tuple[float, float]:
        """(low, high): scores in [low, high) are too close to call."""
        half = self.band_k * self.normal_score_std
        return self.threshold - half, self.threshold + half

    def decide(self, score: float) -> str:
        """OK, UNSURE or DEFECT for one image score."""
        low, high = self.review_band
        if score >= high:
            return "DEFECT"
        if score >= low and high > low:
            return "UNSURE"
        return "DEFECT" if score >= self.threshold else "OK"

    # -------------------------------------------------------------- predict
    def predict(self, images: torch.Tensor) -> Prediction:
        if self.memory_bank is None:
            raise RuntimeError("Model is not fitted. Call fit() or load() first.")
        b = images.shape[0]
        flat, (h, w) = self._embed(images)
        dist = nearest_distances(flat, self.memory_bank).reshape(b, 1, h, w)

        scores = dist.flatten(1).max(dim=1).values
        size = images.shape[-2:]
        maps = F.interpolate(dist, size=size, mode="bilinear", align_corners=False)
        sigma = self.config.blur_sigma
        if sigma > 0:
            kernel = 2 * int(4 * sigma + 0.5) + 1
            maps = gaussian_blur(maps, kernel_size=kernel, sigma=sigma)
        return Prediction(scores=scores.cpu(), anomaly_maps=maps[:, 0].cpu())

    # ---------------------------------------------------------- save / load
    def save(self, path: str | Path) -> None:
        if self.memory_bank is None:
            raise RuntimeError("Nothing to save: model is not fitted.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file first so a crash never leaves a half-written model.
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "format_version": MODEL_FORMAT_VERSION,
            "config": self.config.to_dict(),
            "category": self.category,
            # Plain Python numbers only: the safe loader (weights_only) rejects NumPy types.
            "threshold": float(self.threshold) if self.threshold is not None else None,
            "normal_score_std": float(self.normal_score_std),
            "normal_scores": [float(v) for v in self.normal_scores],
            "band_k": float(self.band_k),
            "version": int(self.version),
            "memory_bank": self.memory_bank.cpu(),
        }, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "PatchCore":
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format_version") != MODEL_FORMAT_VERSION:
            raise ValueError(f"Unsupported model file format in {path}")
        model = cls(PatchCoreConfig.from_dict(state["config"]), device=device)
        model.memory_bank = state["memory_bank"].to(model.device)
        model.threshold = state["threshold"]
        model.normal_score_std = state.get("normal_score_std", 0.0)
        model.normal_scores = list(state.get("normal_scores", []))
        model.band_k = state.get("band_k", model.config.review_band_std)
        model.version = state.get("version", 0)
        model.category = state["category"]
        return model
