"""Meta-learning: learning *how* to learn from inspectors, across product lines.

The feedback loop in ``feedback.py`` has settings that were chosen by hand:
how wide the review band starts, how many reviews to collect before an update,
how much to narrow or widen the band, and what counts as "inspectors rarely /
often disagree". Those settings decide how fast a new product line becomes
trustworthy.

Here they are **learned from other product lines**. Each MVTec AD category is
one task. For a category the system has never seen, it picks the settings that
worked best on the other 14 (leave-one-category-out) and is then judged on the
held-out category only. That is meta-learning in the "learning the learning
rule" sense: the outer loop learns the settings of the inner loop (the
feedback loop), and the inner loop still learns from reviews on the new task.

The search runs on cached image scores, not images, so it needs no GPU once
the scores exist.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .feedback import FeedbackPolicy, simulate_feedback


@dataclass
class ScoreTask:
    """Everything the feedback loop needs from one trained category."""
    name: str
    scores: list[float]
    labels: list[int]
    threshold: float
    normal_scores: list[float]
    normal_score_std: float


@dataclass
class _ScoreModel:
    """Stand-in for PatchCore with only the decision settings (no network)."""
    threshold: float
    normal_score_std: float
    normal_scores: list[float]
    band_k: float = 1.0
    version: int = 0

    @property
    def review_band(self) -> tuple[float, float]:
        half = self.band_k * self.normal_score_std
        return self.threshold - half, self.threshold + half


@dataclass(frozen=True)
class MetaParams:
    """The settings the outer loop learns: starting band width + update rule."""
    band_k0: float = 1.0
    policy: FeedbackPolicy = field(default_factory=FeedbackPolicy)

    def to_dict(self) -> dict:
        return {"band_k0": round(self.band_k0, 4),
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self.policy).items()}}


HAND_SET = MetaParams()   # the settings used everywhere else in this project


def sample_params(rng: np.random.Generator) -> MetaParams:
    every = int(rng.choice([5, 10, 15, 20]))
    low = float(rng.uniform(0.02, 0.2))
    return MetaParams(
        band_k0=float(np.exp(rng.uniform(np.log(0.25), np.log(3.0)))),
        policy=FeedbackPolicy(min_reviews=every, every=every,
                              low_disagreement=low,
                              high_disagreement=float(rng.uniform(max(low + 0.05, 0.2), 0.5)),
                              shrink=float(rng.uniform(0.5, 0.95)),
                              grow=float(rng.uniform(1.05, 2.0))))


def stream_cost(task: ScoreTask, params: MetaParams, review_cost: float,
                seeds=(0, 1, 2), learn: bool = True) -> dict:
    """Cost per image of running the feedback loop on one task.

    A wrong automatic decision costs 1; sending a part to a person costs
    ``review_cost`` (the person is assumed right). Also returns the cost in
    the first quarter of the stream: how good the model is *early* on a new
    product line, which is what meta-learning should improve most.
    """
    model = _ScoreModel(task.threshold, task.normal_score_std, list(task.normal_scores),
                        band_k=params.band_k0)
    policy = params.policy if learn else FeedbackPolicy(min_reviews=10 ** 9, every=10 ** 9)
    total, early, updates = [], [], []
    for s in seeds:
        r = simulate_feedback(copy.copy(model), task.scores, task.labels, policy, seed=s, windows=4)
        def cost(part):
            a = part["adaptive"]
            return a["auto_error_rate"] * (1 - a["review_rate"]) + review_cost * a["review_rate"]
        total.append(cost(r["overall"])); early.append(cost(r["windows"][0])); updates.append(r["updates"])
    return {"cost": float(np.mean(total)), "early_cost": float(np.mean(early)),
            "updates": float(np.mean(updates))}


def meta_learn(tasks: list[ScoreTask], review_cost: float = 0.2, n_candidates: int = 300,
               seed: int = 0, train_seeds=(0, 1, 2), test_seeds=(10, 11, 12, 13, 14)) -> dict:
    """Leave-one-category-out meta-learning of the feedback-loop settings.

    For each held-out category: choose the candidate with the lowest mean cost
    on the other categories (training stream orders), then report its cost on
    the held-out category with *different* stream orders, next to the
    hand-set settings, no learning at all, and an oracle that cheats by
    picking the best candidate on the held-out category itself.
    """
    rng = np.random.default_rng(seed)
    candidates = [HAND_SET] + [sample_params(rng) for _ in range(n_candidates)]
    names = [t.name for t in tasks]
    # train_cost[c, t]: cost of candidate c on task t, training stream orders.
    train_cost = np.array([[stream_cost(t, c, review_cost, train_seeds)["cost"] for t in tasks]
                           for c in candidates])

    rows = []
    for j, task in enumerate(tasks):
        others = [i for i in range(len(tasks)) if i != j]
        chosen = candidates[int(np.argmin(train_cost[:, others].mean(axis=1)))]
        oracle = candidates[int(np.argmin(train_cost[:, j]))]
        res = {
            "no_learning": stream_cost(task, HAND_SET, review_cost, test_seeds, learn=False),
            "hand_set": stream_cost(task, HAND_SET, review_cost, test_seeds),
            "meta_learned": stream_cost(task, chosen, review_cost, test_seeds),
            "oracle": stream_cost(task, oracle, review_cost, test_seeds),
        }
        rows.append({"category": task.name, "n_images": len(task.scores),
                     "chosen": chosen.to_dict(), **res})

    # Settings learned from all 15 categories: what a new, 16th line would get.
    final = candidates[int(np.argmin(train_cost.mean(axis=1)))]
    return {"review_cost": review_cost, "n_candidates": n_candidates, "categories": names,
            "per_category": rows, "learned_from_all": final.to_dict(),
            "hand_set": HAND_SET.to_dict()}


# ------------------------------------------------------------------ I/O
def save_tasks(tasks: list[ScoreTask], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(t) for t in tasks]))
    return path


def load_tasks(path: str | Path) -> list[ScoreTask]:
    return [ScoreTask(**d) for d in json.loads(Path(path).read_text())]


def write_meta_results(results: list[dict], out_dir: str | Path) -> Path:
    """Results for one or more review costs, as JSON and a Markdown table."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metalearn.json").write_text(json.dumps(results, indent=2))
    lines = []
    for res in results:
        rc = res["review_cost"]
        lines += [f"### Review cost = {rc:g} × the cost of a wrong automatic decision", "",
                  "Cost per 100 images on the held-out category (lower is better); "
                  "first quarter of the stream in brackets.", "",
                  "| Category | No learning | Hand-set loop | Meta-learned loop | Oracle |",
                  "|---|---|---|---|---|"]
        f = lambda r: f"{100 * r['cost']:.1f} ({100 * r['early_cost']:.1f})"
        keys = ("no_learning", "hand_set", "meta_learned", "oracle")
        for r in res["per_category"]:
            lines.append(f"| {r['category']} | " + " | ".join(f(r[k]) for k in keys) + " |")
        mean = {k: {m: float(np.mean([r[k][m] for r in res["per_category"]]))
                    for m in ("cost", "early_cost")} for k in keys}
        lines.append("| **mean** | " + " | ".join(f(mean[k]) for k in keys) + " |")
        d = np.array([r["hand_set"]["cost"] - r["meta_learned"]["cost"] for r in res["per_category"]])
        better, worse = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        lines += ["", f"Meta-learned better than hand-set on {better} categories, worse on {worse}, "
                  f"equal on {len(d) - better - worse}. Settings learned from all 15: "
                  f"`{json.dumps(res['learned_from_all'])}`", ""]
    table = out / "metalearn.md"
    table.write_text("\n".join(lines))
    return table
