import torch

from anomaly_inspector.data import split_train_validation, train_samples
from anomaly_inspector.data import test_samples as find_test_samples
from anomaly_inspector.features import PatchFeatureExtractor
from anomaly_inspector.patchcore import PatchCore, greedy_coreset, nearest_distances
from anomaly_inspector.pipeline import evaluate_category


def test_dataset_discovery(dataset_root):
    train = train_samples(dataset_root, "widget")
    test = find_test_samples(dataset_root, "widget")
    assert len(train) == 20
    assert sum(s.label for s in test) == 6
    assert all(s.mask_path is not None for s in test if s.label == 1)


def test_validation_split_is_disjoint(dataset_root):
    fit, val = split_train_validation(train_samples(dataset_root, "widget"), 0.2)
    assert len(val) == 4 and len(fit) == 16
    assert not {s.path for s in fit} & {s.path for s in val}


def test_feature_shape(tiny_config):
    extractor = PatchFeatureExtractor(tiny_config)
    feats = extractor(torch.randn(2, 3, 64, 64))
    # resnet18: layer2 has 128 channels at stride 8, layer3 has 256 at stride 16
    assert feats.shape == (2, 128 + 256, 8, 8)


def test_coreset_returns_unique_indices_and_keeps_outlier():
    torch.manual_seed(0)
    points = torch.randn(500, 16) * 0.1
    points[42] = 50.0  # far from everything else
    idx = greedy_coreset(points, 20, projection_dim=8)
    assert len(idx) == 20 and len(set(idx.tolist())) == 20
    assert 42 in idx.tolist()


def test_coreset_keeps_everything_when_asked_for_more():
    assert len(greedy_coreset(torch.randn(10, 4), 50)) == 10


def test_nearest_distances_matches_brute_force():
    q, m = torch.randn(300, 8), torch.randn(50, 8)
    expected = torch.cdist(q, m).min(dim=1).values
    assert torch.allclose(nearest_distances(q, m, chunk=64), expected)


def test_defects_score_higher_than_good_images(trained_model, dataset_root):
    result = evaluate_category(trained_model, dataset_root, batch_size=4)
    assert result.image_auroc >= 0.9
    assert result.pixel_auroc is not None and result.pixel_auroc >= 0.8


def test_predict_output_shapes(trained_model):
    pred = trained_model.predict(torch.randn(3, 3, 64, 64))
    assert pred.scores.shape == (3,)
    assert pred.anomaly_maps.shape == (3, 64, 64)


def test_save_and_load_roundtrip(trained_model, tmp_path):
    path = tmp_path / "widget.pt"
    trained_model.save(path)
    loaded = PatchCore.load(path, device="cpu")
    x = torch.randn(2, 3, 64, 64)
    assert loaded.category == "widget"
    assert loaded.threshold == trained_model.threshold
    assert torch.allclose(loaded.predict(x).scores, trained_model.predict(x).scores)


def test_review_band_decisions(trained_model):
    low, high = trained_model.review_band
    assert low < trained_model.threshold < high
    assert trained_model.decide(low - 1e-6) == "OK"
    assert trained_model.decide(trained_model.threshold) == "UNSURE"
    assert trained_model.decide(high) == "DEFECT"


def test_review_band_can_be_disabled(trained_model):
    import copy
    model = copy.copy(trained_model)
    model.config = copy.copy(trained_model.config)
    model.config.review_band_std = 0.0
    assert model.decide(model.threshold - 1e-6) == "OK"
    assert model.decide(model.threshold) == "DEFECT"


def test_risk_coverage():
    import numpy as np
    from anomaly_inspector.pipeline import risk_coverage
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 1.05, 0.95, 1.5, 2.0, 3.0])  # two errors near 1.0
    curve = risk_coverage(labels, scores, threshold=1.0, normal_std=0.1, widths=(0, 1))
    assert curve[0]["coverage"] == 1.0 and curve[0]["auto_error_rate"] == 2 / 8
    # +-0.1 around 1.0 defers the two borderline mistakes, so nothing automatic is wrong
    assert curve[1]["review_rate"] == 2 / 8 and curve[1]["auto_error_rate"] == 0.0


def test_evaluation_reports_review_metrics(trained_model, dataset_root):
    r = evaluate_category(trained_model, dataset_root, batch_size=4)
    assert 0.0 <= r.review_rate <= 1.0
    assert r.risk_coverage[0]["band_std"] == 0.0 and r.risk_coverage[0]["review_rate"] == 0.0


def test_review_band_survives_save_and_load(trained_model, tmp_path):
    trained_model.save(tmp_path / "m.pt")
    loaded = PatchCore.load(tmp_path / "m.pt", device="cpu")
    assert loaded.review_band == trained_model.review_band
