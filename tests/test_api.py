import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from anomaly_inspector.api import Settings, create_app
from anomaly_inspector.inspection import inspect_image, overlay


@pytest.fixture
def client(trained_model, tmp_path):
    models = tmp_path / "models"
    trained_model.save(models / "widget.pt")
    app = create_app(Settings(models_dir=models, data_dir=tmp_path / "app", device="cpu"))
    return TestClient(app)


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _upload(client, image, category="widget"):
    return client.post("/api/inspections", data={"category": category},
                       files={"file": ("part.png", _png(image), "image/png")})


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


def test_root_without_frontend_explains_itself(client):
    res = client.get("/")
    assert res.status_code == 200 and "frontend is not built" in res.text


def test_inspection_is_stored_with_severity_and_advice(client, make_image):
    res = _upload(client, make_image(True))
    assert res.status_code == 201
    body = res.json()
    assert body["verdict"] in {"DEFECT", "UNSURE"}
    assert body["severity"] in {"low", "medium", "high"}
    assert body["action"] in {"REVIEW", "HOLD", "REJECT"}
    assert body["advice"]["steps"]

    fetched = client.get(f"/api/inspections/{body['id']}").json()
    assert fetched == body
    for part in ("image", "overlay"):
        r = client.get(f"/api/inspections/{body['id']}/{part}")
        assert r.status_code == 200 and Image.open(io.BytesIO(r.content)).size == (64, 64)


def test_pdf_report(client, make_image):
    rid = _upload(client, make_image(True)).json()["id"]
    res = client.get(f"/api/inspections/{rid}/report")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF")


def test_history_filters_paging_and_stats(client, make_image):
    for seed in range(3):
        _upload(client, make_image(True, seed=seed))
    for seed in range(2):
        _upload(client, make_image(False, seed=100 + seed))

    page = client.get("/api/inspections", params={"limit": 2}).json()
    assert page["total"] == 5 and len(page["items"]) == 2
    defects = client.get("/api/inspections", params={"verdict": "DEFECT"}).json()
    unsure = client.get("/api/inspections", params={"verdict": "UNSURE"}).json()
    assert defects["total"] + unsure["total"] >= 3

    stats = client.get("/api/stats").json()
    assert stats["total"] == 5
    assert stats["unsure"] + stats["defects"] <= 5
    assert "review_rate" in stats
    assert sum(stats["by_severity"].values()) == stats["defects"]
    assert stats["defects"] == defects["total"]
    assert stats["by_category"][0]["category"] == "widget"
    assert sum(d["total"] for d in stats["daily"]) == 5
    assert len(stats["daily"]) == 14


def test_delete_inspection(client, make_image):
    rid = _upload(client, make_image(True)).json()["id"]
    assert client.delete(f"/api/inspections/{rid}").status_code == 204
    assert client.get(f"/api/inspections/{rid}").status_code == 404
    assert client.delete(f"/api/inspections/{rid}").status_code == 404


def test_unknown_category_is_404(client, make_image):
    assert _upload(client, make_image(False), category="nope").status_code == 404


def test_non_image_is_400(client):
    res = client.post("/api/inspections", data={"category": "widget"},
                      files={"file": ("x.txt", b"not an image", "text/plain")})
    assert res.status_code == 400


def test_frontend_is_served_when_built(trained_model, tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=root></div>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    app = create_app(Settings(models_dir=tmp_path / "m", data_dir=tmp_path / "app",
                              static_dir=dist))
    c = TestClient(app)
    assert "root" in c.get("/history").text          # client-side route
    assert c.get("/assets/app.js").status_code == 200
    assert c.get("/api/does-not-exist").status_code == 404
