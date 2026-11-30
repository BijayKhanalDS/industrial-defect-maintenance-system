"""Settings for a PatchCore model.

Everything that changes how a model is built lives here, so a saved model
carries the exact settings it was trained with.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class PatchCoreConfig:
    # Pretrained CNN used as a frozen feature extractor.
    backbone: str = "wide_resnet50_2"
    # Intermediate layers to take features from. Mid-level layers keep
    # enough spatial detail to localise defects while still being semantic.
    layers: tuple[str, ...] = ("layer2", "layer3")
    # Use ImageNet weights. Only turned off in tests (no download needed).
    pretrained: bool = True

    # Images are resized, then centre-cropped.
    image_size: int = 256
    crop_size: int = 224

    # Size of the local neighbourhood each patch feature is averaged over.
    patch_neighbourhood: int = 3
    # Fraction of training patches kept in the memory bank after coreset
    # sampling (the paper reports 1-25% works well).
    coreset_ratio: float = 0.1
    # Random projection size used only to speed up coreset selection.
    coreset_projection_dim: int = 128

    # Gaussian smoothing applied to the anomaly map (sigma = 4 in the paper).
    blur_sigma: float = 4.0

    # Share of the "good" training images held back to set the threshold.
    validation_fraction: float = 0.1
    # Threshold = mean + k * std of the held-out good scores.
    threshold_std_factor: float = 3.0
    # Scores within this many standard deviations of the threshold are
    # "unsure" and go to a person instead of being decided automatically.
    # 0 disables the review band.
    review_band_std: float = 1.0

    seed: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layers"] = list(self.layers)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PatchCoreConfig":
        d = dict(d)
        if "layers" in d:
            d["layers"] = tuple(d["layers"])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood",
    "zipper",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
