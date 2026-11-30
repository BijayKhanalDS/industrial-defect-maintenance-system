"""Command-line interface: `inspector train | evaluate | simulate-feedback | meta-learn | recalibrate | predict | serve`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .config import MVTEC_CATEGORIES, PatchCoreConfig


def _categories(args) -> list[str]:
    if args.all:
        return list(MVTEC_CATEGORIES)
    if not args.category:
        sys.exit("Give --category NAME (repeatable) or --all")
    return args.category


def cmd_train(args) -> None:
    from .pipeline import train_category

    config = PatchCoreConfig(backbone=args.backbone, coreset_ratio=args.coreset_ratio)
    for cat in _categories(args):
        start = time.perf_counter()
        model = train_category(args.data_root, cat, config, args.batch_size, args.device)
        path = Path(args.models) / f"{cat}.pt"
        model.save(path)
        print(f"[{cat}] memory bank {model.memory_bank.shape[0]} patches, "
              f"threshold {model.threshold:.3f}, {time.perf_counter() - start:.0f}s -> {path}")


def cmd_evaluate(args) -> None:
    from .patchcore import PatchCore
    from .pipeline import evaluate_category, write_results

    results = []
    for cat in _categories(args):
        path = Path(args.models) / f"{cat}.pt"
        if not path.exists():
            print(f"[{cat}] skipped: no model at {path}")
            continue
        r = evaluate_category(PatchCore.load(path, args.device), args.data_root, args.batch_size)
        pix = "–" if r.pixel_auroc is None else f"{r.pixel_auroc:.3f}"
        print(f"[{cat}] image AUROC {r.image_auroc:.3f} | pixel AUROC {pix} | F1 {r.f1:.3f} | "
              f"review {100 * r.review_rate:.1f}% -> automatic error "
              f"{100 * r.error_rate_without_review:.1f}% to {100 * r.auto_error_rate:.1f}%")
        results.append(r)
    if results:
        print(f"Results written to {write_results(results, args.out)}")


def cmd_simulate_feedback(args) -> None:
    from .feedback import FeedbackPolicy, simulate_feedback
    from .patchcore import PatchCore
    from .pipeline import test_scores, write_feedback_results

    policy = FeedbackPolicy(every=args.every, min_reviews=args.every)
    results = {}
    for cat in _categories(args):
        path = Path(args.models) / f"{cat}.pt"
        if not path.exists():
            print(f"[{cat}] skipped: no model at {path}")
            continue
        model = PatchCore.load(path, args.device)
        scores, labels = test_scores(model, args.data_root, args.batch_size)
        # Average over several stream orders so one lucky order can't decide the result.
        runs = [simulate_feedback(model, scores, labels, policy, seed=s) for s in range(args.repeats)]
        r = _average_runs(runs)
        o = r["overall"]
        print(f"[{cat}] {r['updates']:.1f} updates | review {100 * o['static']['review_rate']:.1f}% -> "
              f"{100 * o['adaptive']['review_rate']:.1f}% | automatic error "
              f"{100 * o['static']['auto_error_rate']:.1f}% -> {100 * o['adaptive']['auto_error_rate']:.1f}%")
        results[cat] = r
    if results:
        print(f"Results written to {write_feedback_results(results, args.out)}")


def cmd_meta_learn(args) -> None:
    from .metalearn import ScoreTask, load_tasks, meta_learn, save_tasks, write_meta_results

    cache = Path(args.out) / "scores.json"
    if args.scores:
        tasks = load_tasks(args.scores)
    else:
        from .patchcore import PatchCore
        from .pipeline import test_scores
        if not args.data_root:
            raise SystemExit("Give --data-root (to score the test images) or --scores")
        tasks = []
        for cat in _categories(args):
            path = Path(args.models) / f"{cat}.pt"
            if not path.exists():
                print(f"[{cat}] skipped: no model at {path}")
                continue
            model = PatchCore.load(path, args.device)
            scores, labels = test_scores(model, args.data_root, args.batch_size)
            tasks.append(ScoreTask(cat, [float(v) for v in scores], [int(v) for v in labels],
                                   float(model.threshold), [float(v) for v in model.normal_scores],
                                   float(model.normal_score_std)))
        print(f"Scores cached to {save_tasks(tasks, cache)}")
    if len(tasks) < 3:
        raise SystemExit("Meta-learning needs at least 3 categories")
    results = []
    for rc in args.review_cost or [0.1, 0.2, 0.5]:
        print(f"Meta-learning with review cost {rc:g} ({args.candidates} candidate settings, "
              f"{len(tasks)} categories, leave-one-category-out)...")
        results.append(meta_learn(tasks, review_cost=rc, n_candidates=args.candidates, seed=args.seed))
    print(f"Results written to {write_meta_results(results, args.out)}")


def _average_runs(runs: list[dict]) -> dict:
    """Mean of the numeric fields across simulation runs."""
    def avg(items):
        first = items[0]
        if isinstance(first, dict):
            return {k: avg([it[k] for it in items]) for k in first}
        if isinstance(first, list):
            return [avg([it[i] for it in items]) for i in range(len(first))]
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            return sum(items) / len(items)
        return first
    out = avg(runs)
    out["repeats"] = len(runs)
    return out


def cmd_recalibrate(args) -> None:
    from .api import Settings
    from .feedback import FeedbackPolicy, append_history, recalibrate
    from .patchcore import PatchCore
    from .storage import InspectionStore

    settings = Settings(data_dir=Path(args.data_dir), database_url=args.database_url)
    store = InspectionStore(settings.db_url, settings.data_dir / "files")
    path = Path(args.models) / f"{args.category}.pt"
    model = PatchCore.load(path, args.device)
    scores, labels = store.reviews(args.category)
    summary = recalibrate(model, scores, labels, FeedbackPolicy())
    if summary is None:
        sys.exit(f"Only {len(scores)} reviews for {args.category}; need {FeedbackPolicy().min_reviews}.")
    model.save(path)
    append_history(path, summary)
    print(json.dumps(summary, indent=2))


def cmd_predict(args) -> None:
    from PIL import Image

    from .assessment import classify_severity, locate_defect, recommend
    from .inspection import inspect_image, overlay
    from .patchcore import PatchCore

    model = PatchCore.load(args.model, args.device)
    result = inspect_image(model, Image.open(args.image))
    severity = classify_severity(result.score, result.threshold, result.defect_area_pct)
    location = locate_defect(result.anomaly_map, result.threshold)
    advice = recommend(model.category or "", severity, result.defect_area_pct, location,
                       unsure=result.decision == "UNSURE")
    print(json.dumps({
        "verdict": result.decision,
        "severity": severity.value,
        "score": round(result.score, 4),
        "threshold": round(result.threshold, 4),
        "defect_area_pct": round(result.defect_area_pct, 2),
        "location": location,
        "advice": advice.to_dict(),
    }, indent=2))
    if args.save_overlay:
        overlay(result).save(args.save_overlay)
        print(f"Overlay saved to {args.save_overlay}")


def cmd_serve(args) -> None:
    import uvicorn

    from .api import Settings, create_app

    static = Path(args.static_dir) if args.static_dir else None
    if static is None and Path("frontend/dist/index.html").exists():
        static = Path("frontend/dist")
    settings = Settings(models_dir=Path(args.models), data_dir=Path(args.data_dir),
                        database_url=args.database_url, static_dir=static, device=args.device)
    uvicorn.run(create_app(settings), host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inspector", description="PatchCore visual inspection")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, needs_data=True):
        if needs_data:
            sp.add_argument("--data-root", required=True, help="Folder containing MVTec categories")
            sp.add_argument("--category", action="append", help="Category name (repeatable)")
            sp.add_argument("--all", action="store_true", help="All 15 MVTec AD categories")
            sp.add_argument("--batch-size", type=int, default=8)
        sp.add_argument("--models", default=os.environ.get("INSPECTOR_MODELS_DIR", "models"),
                    help="Folder for <category>.pt files")
        sp.add_argument("--device", default=None, help="cpu or cuda (default: auto)")

    t = sub.add_parser("train", help="Build memory banks and thresholds")
    common(t)
    t.add_argument("--backbone", default="wide_resnet50_2")
    t.add_argument("--coreset-ratio", type=float, default=0.1)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="Score trained models on the test split")
    common(e)
    e.add_argument("--out", default="results")
    e.set_defaults(func=cmd_evaluate)

    f = sub.add_parser("simulate-feedback",
                       help="Measure whether learning from reviews helps (static vs learning model)")
    common(f)
    f.add_argument("--every", type=int, default=10, help="Recalibrate after this many reviews")
    f.add_argument("--repeats", type=int, default=5, help="Number of random stream orders")
    f.add_argument("--out", default="results")
    f.set_defaults(func=cmd_simulate_feedback)

    m = sub.add_parser("meta-learn",
                       help="Learn the feedback-loop settings across categories (leave-one-category-out)")
    common(m, needs_data=False)
    m.add_argument("--data-root", help="Folder containing MVTec categories (not needed with --scores)")
    m.add_argument("--category", action="append", help="Category name (repeatable)")
    m.add_argument("--all", action="store_true", help="All 15 MVTec AD categories")
    m.add_argument("--batch-size", type=int, default=8)
    m.add_argument("--scores", help="Cached scores.json from an earlier run (skips the models and images)")
    m.add_argument("--review-cost", type=float, action="append",
                   help="Cost of one review relative to a wrong automatic decision (repeatable; default 0.1, 0.2, 0.5)")
    m.add_argument("--candidates", type=int, default=300, help="Random candidate settings to try")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", default="results")
    m.set_defaults(func=cmd_meta_learn)

    rc = sub.add_parser("recalibrate", help="Update a model from stored inspector reviews")
    rc.add_argument("--category", required=True)
    rc.add_argument("--models", default=os.environ.get("INSPECTOR_MODELS_DIR", "models"))
    rc.add_argument("--data-dir", default=os.environ.get("INSPECTOR_DATA_DIR", "data/app"))
    rc.add_argument("--database-url", default=os.environ.get("DATABASE_URL"))
    rc.add_argument("--device", default=None)
    rc.set_defaults(func=cmd_recalibrate)

    pr = sub.add_parser("predict", help="Inspect one image")
    pr.add_argument("image")
    pr.add_argument("--model", required=True, help="Path to a <category>.pt file")
    pr.add_argument("--save-overlay", help="Where to save the heatmap overlay PNG")
    pr.add_argument("--device", default=None)
    pr.set_defaults(func=cmd_predict)

    s = sub.add_parser("serve", help="Start the web app and API")
    common(s, needs_data=False)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--data-dir", default=os.environ.get("INSPECTOR_DATA_DIR", "data/app"),
                   help="Where uploaded images, heatmaps and the SQLite database are kept")
    s.add_argument("--database-url", default=os.environ.get("DATABASE_URL"),
                   help="SQLAlchemy URL, e.g. postgresql+psycopg://... (default: SQLite)")
    s.add_argument("--static-dir", default=os.environ.get("INSPECTOR_STATIC_DIR"),
                   help="Built frontend folder (default: frontend/dist if present)")
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
