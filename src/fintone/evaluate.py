import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from fintone.io import read_jsonl
from fintone.metrics import LABELS, bootstrap_macro_f1, classification_metrics
from fintone.schema import DomainRecord


def evaluate_predictions(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    truth = read_jsonl(Path(config["test_path"]), DomainRecord)
    predictions = [
        json.loads(line)
        for line in Path(config["predictions_path"]).read_text(encoding="utf-8").splitlines()
        if line
    ]
    by_id = {row["id"]: row for row in predictions}
    missing = [row.id for row in truth if row.id not in by_id]
    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} examples")
    label_to_id = {label: i for i, label in enumerate(LABELS)}
    y_true = np.array([label_to_id[r.label.value] for r in truth])
    y_pred = np.array([label_to_id[by_id[r.id]["label"]] for r in truth])
    probs = np.array([[by_id[r.id]["probabilities"][label] for label in LABELS] for r in truth])
    result = classification_metrics(y_true, y_pred, probs)
    result["macro_f1_ci95"] = bootstrap_macro_f1(
        y_true, y_pred, config["bootstrap_samples"], config["seed"]
    )
    slices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(truth):
        slices[f"sector:{row.sector}"].append(index)
        slices[f"source_type:{row.source_type}"].append(index)
        if any(char.isdigit() for char in row.text):
            slices["has_numeric:true"].append(index)
        if any(token in row.text.lower().split() for token in ("not", "no", "never", "without")):
            slices["has_negation:true"].append(index)
    result["slices"] = {
        name: classification_metrics(y_true[idx], y_pred[idx])
        for name, idx in slices.items()
        if len(idx) >= 2
    }
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    errors = [
        {
            "id": row.id,
            "text": row.text,
            "gold": row.label.value,
            "predicted": by_id[row.id]["label"],
            "sector": row.sector,
        }
        for row in truth
        if by_id[row.id]["label"] != row.label.value
    ]
    (output / "errors.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in errors), encoding="utf-8"
    )
    return result
