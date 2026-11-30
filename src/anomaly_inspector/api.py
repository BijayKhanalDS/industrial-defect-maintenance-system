"""HTTP API and web page for inspecting images with trained models."""

from __future__ import annotations

import base64
import io
import time
from importlib import resources
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from .inspection import inspect_image, overlay
from .patchcore import PatchCore

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class ModelInfo(BaseModel):
    category: str
    threshold: float
    memory_bank_size: int


class InspectionResponse(BaseModel):
    category: str
    verdict: str
    is_defective: bool
    score: float
    threshold: float
    defect_area_pct: float
    latency_ms: float
    overlay_png_base64: str


class ModelRegistry:
    """Loads `<category>.pt` files from a folder on first use and keeps them."""

    def __init__(self, model_dir: str | Path, device: str | None = None):
        self.model_dir = Path(model_dir)
        self.device = device
        self._cache: dict[str, PatchCore] = {}

    def available(self) -> list[str]:
        if not self.model_dir.is_dir():
            return []
        return sorted(p.stem for p in self.model_dir.glob("*.pt"))

    def get(self, category: str) -> PatchCore:
        if category not in self._cache:
            if category not in self.available():
                raise KeyError(category)
            self._cache[category] = PatchCore.load(self.model_dir / f"{category}.pt", self.device)
        return self._cache[category]


def create_app(model_dir: str | Path, device: str | None = None) -> FastAPI:
    registry = ModelRegistry(model_dir, device)
    app = FastAPI(title="Visual Anomaly Inspector", version="0.1.0")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return resources.files("anomaly_inspector").joinpath("web/index.html").read_text()

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "models": len(registry.available())}

    @app.get("/api/models", response_model=list[ModelInfo])
    def list_models() -> list[ModelInfo]:
        out = []
        for name in registry.available():
            m = registry.get(name)
            out.append(ModelInfo(category=name, threshold=m.threshold,
                                 memory_bank_size=int(m.memory_bank.shape[0])))
        return out

    @app.post("/api/inspect/{category}", response_model=InspectionResponse)
    async def inspect(category: str, file: UploadFile = File(...)) -> InspectionResponse:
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

        start = time.perf_counter()
        # Model inference is CPU/GPU-bound; keep it off the event loop.
        result = await run_in_threadpool(inspect_image, model, image)
        latency = (time.perf_counter() - start) * 1000

        buf = io.BytesIO()
        overlay(result).save(buf, format="PNG")
        return InspectionResponse(
            category=category,
            verdict="DEFECT" if result.is_defective else "OK",
            is_defective=result.is_defective,
            score=round(result.score, 4),
            threshold=round(result.threshold, 4),
            defect_area_pct=round(result.defect_area_pct, 2),
            latency_ms=round(latency, 1),
            overlay_png_base64=base64.b64encode(buf.getvalue()).decode("ascii"),
        )

    return app
