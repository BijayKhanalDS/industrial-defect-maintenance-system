import copy
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from anomaly_inspector.api import Settings, create_app
from anomaly_inspector.feedback import (FeedbackPolicy, read_history, recalibrate,
                                        simulate_feedback)
from anomaly_inspector.patchcore import PatchCore
from anomaly_inspector.storage import InspectionStore


def _model(trained_model):
    m = copy.copy(trained_model)
    m.threshold, m.normal_score_std, m.band_k, m.version = 1.0, 0.1, 1.0, 0
    m.normal_scores = list(np.linspace(0.5, 0.8, 10))
    return m


def test_too_few_reviews_changes_nothing(trained_model):
    m = _model(trained_model)
    assert recalibrate(m, [1.0] * 3, [1] * 3) is None
    assert (m.threshold, m.version) == (1.0, 0)


def test_threshold_moves_to_fit_inspectors(trained_model):
    m = _model(trained_model)
    # Inspectors call everything above 1.05 a defect, below it fine.
    scores = [0.92, 0.95, 0.98, 1.0, 1.02, 1.04, 1.06, 1.07, 1.08, 1.09]
    labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    summary = recalibrate(m, scores, labels)
    assert 1.04 < m.threshold < 1.06
    assert summary["version"] == 1 and m.version == 1


def test_band_narrows_when_inspectors_agree(trained_model):
    m = _model(trained_model)
    scores = [0.91, 0.93, 0.95, 0.97, 0.99, 1.01, 1.03, 1.05, 1.07, 1.09]
    labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]  # exactly the model's own lean
    summary = recalibrate(m, scores, labels)
    assert summary["disagreement"] == 0.0 and summary["band"] == "narrowed"
    assert m.band_k == pytest.approx(0.8)


def test_band_widens_when_inspectors_disagree(trained_model):
    m = _model(trained_model)
    scores = list(np.linspace(0.91, 1.09, 20))
    labels = [i % 2 for i in range(20)]  # alternating: scores say nothing about the answer
    summary = recalibrate(m, scores, labels)
    assert summary["disagreement"] > 0.3 and summary["band"] == "widened"


def test_band_width_is_bounded(trained_model):
    m = _model(trained_model)
    m.band_k = 0.26
    recalibrate(m, np.linspace(0.91, 1.09, 10), [0] * 5 + [1] * 5)
    assert m.band_k == FeedbackPolicy().k_min


def test_learned_settings_survive_save_and_load(trained_model, tmp_path):
    m = _model(trained_model)
    recalibrate(m, np.linspace(0.91, 1.09, 10), [0] * 5 + [1] * 5)
    m.save(tmp_path / "m.pt")
    loaded = PatchCore.load(tmp_path / "m.pt", device="cpu")
    assert (loaded.threshold, loaded.band_k, loaded.version) == (m.threshold, m.band_k, 1)
    assert loaded.normal_scores == m.normal_scores


def test_simulation_compares_static_and_adaptive(trained_model):
    m = _model(trained_model)
    rng = np.random.default_rng(1)
    # True boundary at 1.25, but the model starts at 1.0 with band [0.9, 1.1): it calls
    # parts in [1.1, 1.25) defective without asking. Reviews should move it up.
    scores = rng.uniform(0.6, 1.6, 600)
    labels = (scores >= 1.25).astype(int)
    out = simulate_feedback(m, scores, labels, FeedbackPolicy(every=5, min_reviews=5), seed=0)
    assert out["updates"] > 0 and len(out["windows"]) == 4
    last = out["windows"][-1]
    assert last["adaptive"]["auto_error_rate"] < last["static"]["auto_error_rate"]
    assert out["overall"]["adaptive"]["auto_error_rate"] < out["overall"]["static"]["auto_error_rate"]
    assert m.version == 0  # the original model is untouched


def test_old_database_gets_new_columns(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE inspections (id INTEGER PRIMARY KEY, created_at TIMESTAMP, "
                "category VARCHAR(64), filename VARCHAR(255), score FLOAT, threshold FLOAT, "
                "verdict VARCHAR(16), severity VARCHAR(16), defect_area_pct FLOAT, "
                "location VARCHAR(32), action VARCHAR(16), advice_json TEXT, "
                "image_file VARCHAR(128), overlay_file VARCHAR(128), latency_ms FLOAT)")
    con.commit(); con.close()
    InspectionStore(f"sqlite:///{db}", tmp_path / "files")
    cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(inspections)")}
    assert {"review_label", "reviewed_at"} <= cols


def test_reviews_trigger_recalibration_through_the_api(trained_model, tmp_path, make_image):
    import io
    models = tmp_path / "models"
    trained_model.save(models / "widget.pt")
    policy = FeedbackPolicy(every=3, min_reviews=3)
    c = TestClient(create_app(Settings(models_dir=models, data_dir=tmp_path / "app",
                                       device="cpu", feedback=policy)))
    ids = []
    for seed in range(4):
        buf = io.BytesIO(); make_image(seed % 2 == 0, seed=seed).save(buf, format="PNG")
        ids.append(c.post("/api/inspections", data={"category": "widget"},
                          files={"file": ("p.png", buf.getvalue(), "image/png")}).json()["id"])

    assert c.post(f"/api/inspections/{ids[0]}/review", json={"label": "maybe"}).status_code == 422
    assert c.post("/api/inspections/9999/review", json={"label": "OK"}).status_code == 404
    assert c.post("/api/models/widget/recalibrate").status_code == 409  # no reviews yet

    r1 = c.post(f"/api/inspections/{ids[0]}/review", json={"label": "DEFECT"}).json()
    assert r1["inspection"]["review_label"] == "DEFECT" and r1["model_update"] is None
    c.post(f"/api/inspections/{ids[1]}/review", json={"label": "OK"})
    r3 = c.post(f"/api/inspections/{ids[2]}/review", json={"label": "DEFECT"}).json()
    assert r3["model_update"] is not None and r3["model_update"]["version"] == 1

    info = c.get("/api/models").json()[0]
    assert info["version"] == 1 and info["reviews_total"] == 3
    assert info["reviews_since_update"] == 0 and info["next_update_in"] == 3
    assert len(c.get("/api/models/widget/history").json()) == 1
    assert len(read_history(models / "widget.pt")) == 1
    assert PatchCore.load(models / "widget.pt").version == 1  # saved to disk

    stats = c.get("/api/stats").json()
    assert stats["reviewed"] == 3
