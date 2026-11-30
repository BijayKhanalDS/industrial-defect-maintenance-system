import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from anomaly_inspector.api import create_app
from anomaly_inspector.inspection import inspect_image, overlay


@pytest.fixture
def client(trained_model, tmp_path):
    trained_model.save(tmp_path / "widget.pt")
    return TestClient(create_app(tmp_path, device="cpu"))


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def test_inspect_image_flags_defect(trained_model, make_image):
    good = inspect_image(trained_model, make_image(defective=False))
    bad = inspect_image(trained_model, make_image(defective=True))
    assert bad.score > good.score
    assert bad.is_defective
    assert overlay(bad).size == (64, 64)


def test_health_and_models(client):
    assert client.get("/api/health").json() == {"status": "ok", "models": 1}
    models = client.get("/api/models").json()
    assert models[0]["category"] == "widget" and models[0]["threshold"] > 0


def test_index_page_is_served(client):
    res = client.get("/")
    assert res.status_code == 200 and "Visual Anomaly Inspector" in res.text


def test_inspect_endpoint(client, make_image):
    res = client.post("/api/inspect/widget",
                      files={"file": ("x.png", _png(make_image(True)), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"] == "DEFECT"
    png = base64.b64decode(body["overlay_png_base64"])
    assert Image.open(io.BytesIO(png)).size == (64, 64)


def test_unknown_category_is_404(client, make_image):
    res = client.post("/api/inspect/nope",
                      files={"file": ("x.png", _png(make_image(False)), "image/png")})
    assert res.status_code == 404


def test_non_image_is_400(client):
    res = client.post("/api/inspect/widget",
                      files={"file": ("x.txt", b"not an image", "text/plain")})
    assert res.status_code == 400
