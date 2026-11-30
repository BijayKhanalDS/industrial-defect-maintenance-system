import numpy as np
import pytest

from anomaly_inspector.assessment import (Severity, classify_severity, locate_defect,
                                          recommend)


@pytest.mark.parametrize("score, area, expected", [
    (0.9, 0.0, Severity.NONE),
    (1.1, 0.5, Severity.LOW),
    (1.4, 0.5, Severity.MEDIUM),   # by score ratio
    (1.1, 4.0, Severity.MEDIUM),   # by area
    (2.0, 0.5, Severity.HIGH),     # by score ratio
    (1.1, 12.0, Severity.HIGH),    # by area
])
def test_severity_levels(score, area, expected):
    assert classify_severity(score, 1.0, area) is expected


def test_locate_defect():
    amap = np.zeros((90, 90))
    amap[5:20, 70:85] = 5.0
    assert locate_defect(amap, 1.0) == "top right"
    amap = np.zeros((90, 90))
    amap[40:50, 40:50] = 5.0
    assert locate_defect(amap, 1.0) == "centre"
    assert locate_defect(np.zeros((10, 10)), 1.0) is None


def test_recommendations_escalate_with_severity():
    actions = [recommend("bottle", s, 1.0, "centre").action for s in Severity]
    assert actions == ["PASS", "REVIEW", "HOLD", "REJECT"]


def test_texture_and_object_advice_differ():
    texture = recommend("carpet", Severity.MEDIUM, 1.0, None)
    obj = recommend("bottle", Severity.MEDIUM, 1.0, None)
    assert "material supply" in " ".join(texture.steps)
    assert "tooling" in " ".join(obj.steps)


def test_widespread_anomaly_suggests_camera_check():
    advice = recommend("bottle", Severity.HIGH, 40.0, "centre")
    assert "camera" in advice.steps[-1]


def test_unsure_advice_asks_for_a_person():
    advice = recommend("bottle", Severity.LOW, 0.5, "centre", unsure=True)
    assert advice.action == "REVIEW"
    assert "unsure" in advice.summary
