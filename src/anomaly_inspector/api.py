"""HTTP API: run inspections, browse history, statistics and PDF reports.

Also serves the built React frontend (frontend/dist) when it is available.
"""

from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from .assessment import classify_severity, locate_defect, recommend
from .feedback import FeedbackPolicy, append_history, read_history, recalibrate
from .inspection import inspect_image, overlay
from .patchcore import PatchCore
from .report import build_report
from .storage import InspectionStore

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@dataclass
class Settings:
    models_dir: Path = Path("models")
    data_dir: Path = Path("data/app")
    database_url: str | None = None          # default: SQLite file in data_dir
    static_dir: Path | None = None           # built frontend; None = API only
    device: str | None = None
    feedback: FeedbackPolicy = FeedbackPolicy()

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{self.data_dir / 'inspections.db'}"


class ModelRegistry:
    """Loads `<category>.pt` files from a folder on first use and keeps them."""

    def __init__(self, model_dir: Path, device: str | None = None):
        self.model_dir = Path(model_dir)
        self.device = device
        self._cache: dict[str, PatchCore] = {}

    def available(self) -> list[str]:
        if not self.model_dir.is_dir():
            return []
        return sorted(p.stem for p in self.model_dir.glob("*.pt"))

    def path(self, category: str) -> Path:
        return self.model_dir / f"{category}.pt"

    def get(self, category: str) -> PatchCore:
        if category not in self._cache:
            if category not in self.available():
                raise KeyError(category)
            self._cache[category] = PatchCore.load(self.path(category), self.device)
        return self._cache[category]


class ReviewIn(BaseModel):
    label: Literal["OK", "DEFECT"]


def _run_inspection(model: PatchCore, category: str, image: Image.Image) -> dict:
    start = time.perf_counter()
    result = inspect_image(model, image)
    latency = (time.perf_counter() - start) * 1000
    severity = classify_severity(result.score, result.threshold, result.defect_area_pct)
    location = locate_defect(result.anomaly_map, result.threshold)
    advice = recommend(category, severity, result.defect_area_pct, location,
                       unsure=result.decision == "UNSURE")
    return {
        "fields": dict(
            category=category, score=result.score, threshold=result.threshold,
            verdict=result.decision, severity=severity.value,
            defect_area_pct=result.defect_area_pct, location=location,
            action=advice.action, advice=advice.to_dict(), latency_ms=latency),
        "image": Image.fromarray(result.image),
        "overlay": overlay(result),
    }


def create_app(settings: Settings) -> FastAPI:
    registry = ModelRegistry(settings.models_dir, settings.device)
    store = InspectionStore(settings.db_url, settings.data_dir / "files")
    policy = settings.feedback
    update_lock = threading.Lock()

    def _last_update(category: str) -> datetime | None:
        hist = read_history(registry.path(category))
        return datetime.fromisoformat(hist[-1]["time"]) if hist else None

    def _feedback_status(category: str) -> dict:
        total, _ = store.reviews(category)
        since, _ = store.reviews(category, since=_last_update(category))
        return {"reviews_total": len(total), "reviews_since_update": len(since),
                "update_every": policy.every,
                "next_update_in": max(0, policy.every - len(since),
                                      policy.min_reviews - len(total))}

    def _recalibrate(category: str) -> dict | None:
        # All reviews so far are used; the model file and its history are updated together.
        with update_lock:
            model = registry.get(category)
            scores, labels = store.reviews(category)
            summary = recalibrate(model, scores, labels, policy)
            if summary is not None:
                model.save(registry.path(category))
                append_history(registry.path(category), summary)
            return summary
    app = FastAPI(title="Visual Anomaly Inspector", version="0.2.0")
    app.state.store = store

    def _record_or_404(inspection_id: int):
        record = store.get(inspection_id)
        if record is None:
            raise HTTPException(404, f"Inspection {inspection_id} not found")
        return record

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "models": len(registry.available())}

    @app.get("/api/models")
    def list_models() -> list[dict]:
        out = []
        for name in registry.available():
            m = registry.get(name)
            low, high = m.review_band
            hist = read_history(registry.path(name))
            out.append({"category": name, "threshold": m.threshold,
                        "review_band": [low, high], "band_k": m.band_k, "version": m.version,
                        "last_update": hist[-1]["time"] if hist else None,
                        "memory_bank_size": int(m.memory_bank.shape[0]),
                        **_feedback_status(name)})
        return out

    @app.post("/api/inspections", status_code=201)
    async def create_inspection(category: str = Form(...), file: UploadFile = File(...)) -> dict:
        try:
            model = registry.get(category)
        except KeyError:
            raise HTTPException(404, f"No trained model for category '{category}'")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image is larger than 10 MB")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "File is not a readable image")

        # Inference is CPU/GPU-bound; keep it off the event loop.
        out = await run_in_threadpool(_run_inspection, model, category, image)
        record = store.add(image=out["image"], overlay=out["overlay"],
                           filename=(file.filename or "upload")[:255], **out["fields"])
        return record.to_dict()

    @app.get("/api/models/{category}/history")
    def model_history(category: str) -> list[dict]:
        if category not in registry.available():
            raise HTTPException(404, f"No trained model for category '{category}'")
        return read_history(registry.path(category))

    @app.post("/api/models/{category}/recalibrate")
    def force_recalibrate(category: str) -> dict:
        if category not in registry.available():
            raise HTTPException(404, f"No trained model for category '{category}'")
        summary = _recalibrate(category)
        if summary is None:
            raise HTTPException(409, f"Need at least {policy.min_reviews} reviews to recalibrate")
        return summary

    @app.post("/api/inspections/{inspection_id}/review")
    def review_inspection(inspection_id: int, body: ReviewIn) -> dict:
        record = store.record_review(inspection_id, body.label)
        if record is None:
            raise HTTPException(404, f"Inspection {inspection_id} not found")
        update = None
        if record.category in registry.available():
            status = _feedback_status(record.category)
            if status["next_update_in"] == 0:
                update = _recalibrate(record.category)
        return {"inspection": record.to_dict(), "model_update": update}

    @app.get("/api/inspections")
    def list_inspections(limit: int = Query(25, ge=1, le=200), offset: int = Query(0, ge=0),
                         category: str | None = None, verdict: str | None = None,
                         severity: str | None = None, needs_review: bool = False) -> dict:
        rows, total = store.list(limit=limit, offset=offset, category=category,
                                 verdict=verdict, severity=severity, needs_review=needs_review)
        return {"items": [r.to_dict() for r in rows], "total": total}

    @app.get("/api/inspections/{inspection_id}")
    def get_inspection(inspection_id: int) -> dict:
        return _record_or_404(inspection_id).to_dict()

    @app.get("/api/inspections/{inspection_id}/image")
    def get_image(inspection_id: int):
        return FileResponse(store.file_path(_record_or_404(inspection_id).image_file))

    @app.get("/api/inspections/{inspection_id}/overlay")
    def get_overlay(inspection_id: int):
        return FileResponse(store.file_path(_record_or_404(inspection_id).overlay_file))

    @app.get("/api/inspections/{inspection_id}/report")
    def get_report(inspection_id: int) -> Response:
        r = _record_or_404(inspection_id)
        pdf = build_report(r, store.file_path(r.image_file), store.file_path(r.overlay_file))
        return Response(pdf, media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="inspection-{r.id}.pdf"'})

    @app.delete("/api/inspections/{inspection_id}", status_code=204)
    def delete_inspection(inspection_id: int) -> Response:
        if not store.delete(inspection_id):
            raise HTTPException(404, f"Inspection {inspection_id} not found")
        return Response(status_code=204)

    @app.get("/api/stats")
    def stats(days: int = Query(14, ge=1, le=90)) -> dict:
        return store.stats(days)

    _mount_frontend(app, settings.static_dir)
    return app


def _mount_frontend(app: FastAPI, static_dir: Path | None) -> None:
    index = static_dir / "index.html" if static_dir else None
    if index is None or not index.exists():
        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def no_frontend() -> str:
            return ("<h1>Visual Anomaly Inspector API</h1><p>The frontend is not built. "
                    "Run <code>npm run build</code> in <code>frontend/</code>, or open "
                    "<a href='/docs'>/docs</a> for the API.</p>")
        return

    app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

    # Single-page app: any non-API path returns index.html and React routes it.
    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        candidate = (static_dir / path).resolve()
        if path and candidate.is_file() and static_dir.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(index)
