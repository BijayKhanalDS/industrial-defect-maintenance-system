"""Command-line interface: `inspector train | evaluate | predict | serve`."""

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
