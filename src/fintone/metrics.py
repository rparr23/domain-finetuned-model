from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

LABELS = ["negative", "neutral", "positive"]


def expected_calibration_error(
    y_true: Sequence[int], probabilities: np.ndarray, bins: int = 10
) -> float:
    predictions, confidence = probabilities.argmax(axis=1), probabilities.max(axis=1)
    edges, error = np.linspace(0, 1, bins + 1), 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            error += mask.mean() * abs(
                (predictions[mask] == np.asarray(y_true)[mask]).mean() - confidence[mask].mean()
            )
    return float(error)


def classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], probabilities: np.ndarray | None = None
) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(3), zero_division=0
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(3)).tolist(),
    }
    if probabilities is not None:
        result["ece"] = expected_calibration_error(y_true, probabilities)
    return result


def bootstrap_macro_f1(
    y_true: np.ndarray, y_pred: np.ndarray, samples: int = 1000, seed: int = 42
) -> list[float]:
    rng, scores = np.random.default_rng(seed), []
    for _ in range(samples):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(classification_metrics(y_true[idx], y_pred[idx])["macro_f1"])
    return [float(x) for x in np.quantile(scores, [0.025, 0.975])]
