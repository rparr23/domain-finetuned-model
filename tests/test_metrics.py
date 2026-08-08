import numpy as np

from fintone.metrics import classification_metrics, expected_calibration_error


def test_perfect_predictions() -> None:
    metrics = classification_metrics([0, 1, 2], [0, 1, 2], np.eye(3))
    assert metrics["macro_f1"] == 1.0
    assert metrics["ece"] == 0.0


def test_ece_is_bounded() -> None:
    value = expected_calibration_error([0, 1], np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]]))
    assert 0 <= value <= 1
