import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fintone.io import read_jsonl
from fintone.metrics import LABELS, classification_metrics
from fintone.schema import DomainRecord


def train_baseline(dataset_dir: Path, output_dir: Path) -> dict:
    train = read_jsonl(dataset_dir / "train.jsonl", DomainRecord)
    test = read_jsonl(dataset_dir / "test.jsonl", DomainRecord)
    label_to_id = {label: i for i, label in enumerate(LABELS)}
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            (
                "classifier",
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            ),
        ]
    )
    model.fit([r.text for r in train], [label_to_id[r.label.value] for r in train])
    predictions = model.predict([r.text for r in test])
    raw_prob = model.predict_proba([r.text for r in test])
    probabilities = np.zeros((len(test), 3))
    probabilities[:, model.named_steps["classifier"].classes_] = raw_prob
    y_true = [label_to_id[r.label.value] for r in test]
    logistic = classification_metrics(y_true, predictions, probabilities)
    majority_id = Counter(label_to_id[r.label.value] for r in train).most_common(1)[0][0]
    majority = classification_metrics(y_true, [majority_id] * len(test))
    metrics = {"majority": majority, "tfidf_logistic_regression": logistic}
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "tfidf_logreg.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
