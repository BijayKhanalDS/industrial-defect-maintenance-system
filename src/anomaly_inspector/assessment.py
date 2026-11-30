"""Turning a raw anomaly score into a severity level and maintenance advice.

Severity uses two signals that are already on a comparable scale for every
category, so no per-category tuning is needed:

* **score ratio** = image score / threshold. 1.0 is the decision boundary;
  2.0 means the worst patch is twice as far from "normal" as the boundary.
* **flagged area** = percentage of pixels whose anomaly value is above the
  threshold. A tiny but extreme spot and a large, mild blemish both matter.

The recommendations are plain rules. They are meant as a readable starting
point that a plant would adapt, not as learned behaviour.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

import numpy as np

TEXTURE_CATEGORIES = {"carpet", "grid", "leather", "tile", "wood"}


class Severity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class SeverityRules:
    medium_ratio: float = 1.3
    high_ratio: float = 1.8
    medium_area_pct: float = 3.0
    high_area_pct: float = 10.0
    # Anomalies covering this much of the image are often an imaging problem
    # (lighting, focus, part not seated) rather than a product defect.
    widespread_area_pct: float = 25.0


def classify_severity(score: float, threshold: float, area_pct: float,
                      rules: SeverityRules = SeverityRules()) -> Severity:
    if score < threshold:
        return Severity.NONE
    ratio = score / threshold
    if ratio >= rules.high_ratio or area_pct >= rules.high_area_pct:
        return Severity.HIGH
    if ratio >= rules.medium_ratio or area_pct >= rules.medium_area_pct:
        return Severity.MEDIUM
    return Severity.LOW


def locate_defect(anomaly_map: np.ndarray, threshold: float) -> str | None:
    """Name the part of the image (3x3 grid) where the anomaly is centred."""
    mask = anomaly_map >= threshold
    if not mask.any():
        return None
    weights = np.where(mask, anomaly_map, 0.0)
    ys, xs = np.indices(anomaly_map.shape)
    cy = float((ys * weights).sum() / weights.sum()) / anomaly_map.shape[0]
    cx = float((xs * weights).sum() / weights.sum()) / anomaly_map.shape[1]
    row = ("top", "middle", "bottom")[min(2, int(cy * 3))]
    col = ("left", "centre", "right")[min(2, int(cx * 3))]
    return "centre" if (row, col) == ("middle", "centre") else f"{row} {col}"


@dataclass
class MaintenanceAdvice:
    action: str              # PASS / REVIEW / HOLD / REJECT
    priority: str            # none / low / medium / high
    summary: str
    steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def recommend(category: str, severity: Severity, area_pct: float,
              location: str | None, rules: SeverityRules = SeverityRules(),
              unsure: bool = False) -> MaintenanceAdvice:
    where = f" in the {location} area" if location else ""
    if unsure:
        # The score is within normal variation of the threshold: the model
        # can't tell, so a person decides, and their answer becomes data.
        return MaintenanceAdvice(
            "REVIEW", "medium", "Too close to call: the model is unsure about this part.",
            [f"Have an inspector check the part{where or ''} by eye and record PASS or DEFECT.",
             "Keep the image and the inspector's decision; reviewed borderline cases are the "
             "most useful data for retuning the threshold.",
             "If many parts land here, recalibrate the model on recent good images "
             "(lighting or material may have drifted)."])
    is_texture = category in TEXTURE_CATEGORIES
    process = ("material supply and surface treatment" if is_texture
               else "handling, assembly and tooling stations")

    if severity is Severity.NONE:
        return MaintenanceAdvice("PASS", "none", "No anomaly detected.",
                                 ["Release the part to the next process step."])

    if severity is Severity.LOW:
        advice = MaintenanceAdvice(
            "REVIEW", "low", f"Minor anomaly{where}.",
            [f"Have an operator check the {location or 'flagged'} area by eye.",
             "Log the result; if the operator finds no defect, mark it as a false alarm.",
             f"If several parts in one shift are flagged, inspect the {process}."])
    elif severity is Severity.MEDIUM:
        advice = MaintenanceAdvice(
            "HOLD", "medium", f"Clear anomaly{where}.",
            ["Move the part to the quarantine area for manual inspection.",
             f"Check the {process} for wear, contamination or misalignment.",
             "Inspect the next 10 parts with extra care."])
    else:
        advice = MaintenanceAdvice(
            "REJECT", "high", f"Severe anomaly{where}.",
            ["Reject the part.",
             f"Pause the line and inspect the {process} before restarting.",
             "Open a maintenance ticket with this report attached.",
             "Re-inspect parts produced since the last good inspection."])

    if area_pct >= rules.widespread_area_pct:
        advice.steps.append(
            f"{area_pct:.0f}% of the image is flagged; first rule out a camera "
            "problem (lighting, focus, part position).")
    return advice
