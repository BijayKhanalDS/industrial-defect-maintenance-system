"""Training and evaluation for one category at a time."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from .config import PatchCoreConfig
from .data import InspectionDataset, split_train_validation, test_samples, train_samples
from .patchcore import PatchCore


def _loader(samples, config: PatchCoreConfig, batch_size: int) -> DataLoader:
    ds = InspectionDataset(samples, config.image_size, config.crop_size)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def train_category(data_root: str | Path, category: str, config: PatchCoreConfig,
                   batch_size: int = 8, device: str | None = None) -> PatchCore:
    samples = train_samples(Path(data_root), category)
    fit_set, val_set = split_train_validation(samples, config.validation_fraction, config.seed)
    model = PatchCore(config, device=device)
    model.category = category
    model.fit(_loader(fit_set, config, batch_size))
    model.calibrate_threshold(_loader(val_set, config, batch_size))
    return model


@dataclass
class EvaluationResult:
    category: str
    n_images: int
    n_defective: int
    image_auroc: float
    pixel_auroc: float | None
    threshold: float
    precision: float
    recall: float
    f1: float
    best_f1: float
    best_f1_threshold: float
    ms_per_image: float

    def to_dict(self) -> dict:
        return asdict(self)


def _best_f1(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Highest F1 over all thresholds. Uses test labels: for reference only."""
    best, best_t = 0.0, float(scores.max())
    for t in np.unique(scores):
        f = f1_score(labels, scores >= t, zero_division=0)
        if f > best:
            best, best_t = f, float(t)
    return float(best), best_t


def evaluate_category(model: PatchCore, data_root: str | Path, batch_size: int = 8
                      ) -> EvaluationResult:
    if model.threshold is None:
        raise RuntimeError("Model has no threshold; train it with train_category().")
    samples = test_samples(Path(data_root), model.category)
    loader = _loader(samples, model.config, batch_size)

    scores, labels, pix_scores, pix_labels = [], [], [], []
    has_masks = any(s.mask_path is not None for s in samples)
    start = time.perf_counter()
    for images, y, masks in loader:
        pred = model.predict(images)
        scores.append(pred.scores.numpy())
        labels.append(np.asarray(y))
        if has_masks:
            # Store at reduced precision to keep memory small; ranks are unaffected.
            pix_scores.append(pred.anomaly_maps.numpy().astype(np.float16).ravel())
            pix_labels.append(masks[:, 0].numpy().astype(np.uint8).ravel())
    elapsed = time.perf_counter() - start

    scores = np.concatenate(scores)
    labels = np.concatenate(labels)
    decisions = scores >= model.threshold
    pixel_auroc = None
    if has_masks:
        pl = np.concatenate(pix_labels)
        if 0 < pl.sum() < pl.size:
            pixel_auroc = float(roc_auc_score(pl, np.concatenate(pix_scores).astype(np.float32)))
    best_f1, best_t = _best_f1(labels, scores)

    return EvaluationResult(
        category=model.category,
        n_images=int(labels.size),
        n_defective=int(labels.sum()),
        image_auroc=float(roc_auc_score(labels, scores)),
        pixel_auroc=pixel_auroc,
        threshold=float(model.threshold),
        precision=float(precision_score(labels, decisions, zero_division=0)),
        recall=float(recall_score(labels, decisions, zero_division=0)),
        f1=float(f1_score(labels, decisions, zero_division=0)),
        best_f1=best_f1,
        best_f1_threshold=best_t,
        ms_per_image=1000 * elapsed / max(1, labels.size),
    )


def write_results(results: list[EvaluationResult], out_dir: str | Path) -> Path:
    """Save results as JSON and a Markdown table you can paste into the README."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps([r.to_dict() for r in results], indent=2))

    def fmt(v):
        return "–" if v is None else f"{v:.3f}"

    rows = ["| Category | Image AUROC | Pixel AUROC | Precision | Recall | F1 |",
            "|---|---|---|---|---|---|"]
    for r in results:
        rows.append(f"| {r.category} | {fmt(r.image_auroc)} | {fmt(r.pixel_auroc)} | "
                    f"{fmt(r.precision)} | {fmt(r.recall)} | {fmt(r.f1)} |")
    if len(results) > 1:
        mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(
            x is not None for x in xs) else None
        rows.append(
            f"| **mean** | {fmt(mean([r.image_auroc for r in results]))} | "
            f"{fmt(mean([r.pixel_auroc for r in results]))} | "
            f"{fmt(mean([r.precision for r in results]))} | "
            f"{fmt(mean([r.recall for r in results]))} | {fmt(mean([r.f1 for r in results]))} |")
    table = out / "results.md"
    table.write_text("\n".join(rows) + "\n")
    return table
