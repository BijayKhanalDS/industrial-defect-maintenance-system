"""Learning from inspectors: the model adjusts its decisions from human reviews.

This closes a monitoring-and-control loop:

* **Monitor**: the model knows when a score is too close to call (review band)
  and sends that part to a person.
* **Control**: the person's decision comes back. After enough reviews the
  model (1) moves its threshold to fit what inspectors decided, and
  (2) adjusts how much it trusts itself: if inspectors rarely contradict
  the side of the threshold the model was leaning to, it narrows the review
  band and defers less; if they often do, it widens the band and defers more.

The backbone and memory bank never change here; only the decision settings
do, so an update is fast, auditable and easy to undo.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .patchcore import PatchCore


@dataclass(frozen=True)
class FeedbackPolicy:
    min_reviews: int = 10           # don't recalibrate on fewer reviews than this
    every: int = 10                 # recalibrate after this many new reviews
    low_disagreement: float = 0.10  # below this, the model was right: narrow the band
    high_disagreement: float = 0.30 # above this, the model was often wrong: widen it
    shrink: float = 0.8
    grow: float = 1.25
    k_min: float = 0.25             # band half-width limits, in std of normal scores
    k_max: float = 3.0


def _best_threshold(scores: np.ndarray, labels: np.ndarray, current: float) -> float:
    """Threshold with the fewest errors; ties go to the one closest to `current`."""
    s = np.unique(scores)
    candidates = np.concatenate([[current], (s[:-1] + s[1:]) / 2, [s[0] - 1e-6, s[-1] + 1e-6]])
    errors = np.array([np.sum((scores >= t) != labels) for t in candidates])
    best = candidates[errors == errors.min()]
    return float(best[np.argmin(np.abs(best - current))])


def recalibrate(model: PatchCore, review_scores, review_labels,
                policy: FeedbackPolicy = FeedbackPolicy()) -> dict | None:
    """Update the model's threshold and band width from reviewed cases.

    review_labels: 1 = inspector said DEFECT, 0 = PASS. Returns a summary of
    the update, or None if there are too few reviews.
    """
    scores = np.asarray(review_scores, dtype=float)
    labels = np.asarray(review_labels, dtype=int)
    if scores.size < policy.min_reviews:
        return None

    # Threshold: fit the reviews together with the held-out good images, so a
    # run of reviews can't make the model forget what normal parts look like.
    normal = np.asarray(model.normal_scores, dtype=float)
    all_scores = np.concatenate([normal, scores])
    all_labels = np.concatenate([np.zeros(normal.size, int), labels])
    old_t, old_k = model.threshold, model.band_k
    new_t = _best_threshold(all_scores, all_labels, old_t)

    # Self-trust: how often did inspectors disagree with the side of the
    # (new) threshold each reviewed score falls on?
    disagreement = float(np.mean((scores >= new_t) != labels.astype(bool)))
    if disagreement < policy.low_disagreement:
        new_k = old_k * policy.shrink
    elif disagreement > policy.high_disagreement:
        new_k = old_k * policy.grow
    else:
        new_k = old_k
    new_k = float(np.clip(new_k, policy.k_min, policy.k_max))

    model.threshold, model.band_k = new_t, new_k
    model.version += 1
    return {
        "version": model.version,
        "time": datetime.now(timezone.utc).isoformat(),
        "reviews_used": int(scores.size),
        "disagreement": round(disagreement, 4),
        "threshold": {"old": round(old_t, 6), "new": round(new_t, 6)},
        "band_k": {"old": round(old_k, 4), "new": round(new_k, 4)},
        "band": "narrowed" if new_k < old_k else "widened" if new_k > old_k else "unchanged",
    }


def history_path(model_path: Path) -> Path:
    return model_path.with_name(model_path.stem + ".history.json")


def append_history(model_path: Path, entry: dict) -> None:
    path = history_path(model_path)
    log = json.loads(path.read_text()) if path.exists() else []
    log.append(entry)
    path.write_text(json.dumps(log, indent=2))


def read_history(model_path: Path) -> list[dict]:
    path = history_path(model_path)
    return json.loads(path.read_text()) if path.exists() else []


# ---------------------------------------------------------------- simulation
def simulate_feedback(model: PatchCore, scores, labels, policy: FeedbackPolicy = FeedbackPolicy(),
                      seed: int = 0, windows: int = 4) -> dict:
    """Does learning from reviews help? A prequential (test-then-train) stream.

    Images arrive in random order. Each is first decided with the model's
    *current* settings; only then, if it was sent to review, does its true
    label (standing in for the inspector) become a review the model may learn
    from. A static copy that never learns sees the same stream.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    order = np.random.default_rng(seed).permutation(scores.size)

    import copy
    adaptive = copy.copy(model)
    adaptive.normal_scores = list(model.normal_scores)
    static_low, static_high = model.review_band

    rev_s, rev_y, since = [], [], 0
    log = []
    for step, i in enumerate(order):
        s, y = scores[i], labels[i]
        d_static = _decision(s, static_low, static_high)
        low, high = adaptive.review_band
        d_adapt = _decision(s, low, high)
        log.append((d_static, d_adapt, y))
        if d_adapt == "UNSURE":
            rev_s.append(s); rev_y.append(y); since += 1
            if since >= policy.every and recalibrate(adaptive, rev_s, rev_y, policy):
                since = 0

    def summarise(rows):
        out = {}
        for name, k in (("static", 0), ("adaptive", 1)):
            dec = np.array([r[k] for r in rows]); y = np.array([r[2] for r in rows])
            auto = dec != "UNSURE"
            wrong = (dec[auto] == "DEFECT") != y[auto].astype(bool)
            out[name] = {"review_rate": float(1 - auto.mean()),
                         "auto_error_rate": float(wrong.mean()) if auto.any() else 0.0,
                         "missed_defects": int(np.sum((dec == "OK") & (y == 1)))}
        return out

    chunks = np.array_split(np.arange(len(log)), windows)
    return {
        "n_images": int(scores.size),
        "updates": adaptive.version - model.version,
        "final_threshold": adaptive.threshold, "final_band_k": adaptive.band_k,
        "overall": summarise(log),
        "windows": [{"window": w + 1, **summarise([log[j] for j in c])} for w, c in enumerate(chunks)],
        "policy": asdict(policy),
    }


def _decision(score: float, low: float, high: float) -> str:
    if score >= high:
        return "DEFECT"
    if score >= low and high > low:
        return "UNSURE"
    return "OK"
