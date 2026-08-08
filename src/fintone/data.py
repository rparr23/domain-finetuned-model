import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import yaml
from sklearn.model_selection import GroupShuffleSplit

from fintone.io import read_jsonl, write_jsonl
from fintone.schema import DomainRecord


def fingerprint(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9 ]", "", " ".join(text.lower().split()))
    return hashlib.sha256(normalized.encode()).hexdigest()


def prepare(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rows = read_jsonl(Path(config["input_path"]), DomainRecord)
    allowed = set(config["allowed_licenses"])
    if disallowed := sorted({r.license for r in rows} - allowed):
        raise ValueError(f"Disallowed licenses: {disallowed}")

    unique: dict[str, DomainRecord] = {}
    for row in rows:
        if not config["min_chars"] <= len(row.text) <= config["max_chars"]:
            continue
        unique.setdefault(fingerprint(row.text), row)
    clean = sorted(unique.values(), key=lambda row: row.id)
    if len(clean) < 9:
        raise ValueError("At least 9 valid unique records are required for a three-way split")

    groups = [f"{r.issuer_id}:{r.source_id}" for r in clean]
    holdout = 1 - float(config["train_fraction"])
    first = GroupShuffleSplit(n_splits=1, test_size=holdout, random_state=config["seed"])
    train_idx, temp_idx = next(first.split(clean, groups=groups))
    train = [clean[i] for i in train_idx]
    temp = [clean[i] for i in temp_idx]
    temp_groups = [groups[i] for i in temp_idx]
    test_share = config["test_fraction"] / (config["test_fraction"] + config["validation_fraction"])
    second = GroupShuffleSplit(n_splits=1, test_size=test_share, random_state=config["seed"])
    val_idx, test_idx = next(second.split(temp, groups=temp_groups))
    validation, test = [temp[i] for i in val_idx], [temp[i] for i in test_idx]

    output = Path(config["output_dir"])
    for name, split in (("train", train), ("validation", validation), ("test", test)):
        write_jsonl(output / f"{name}.jsonl", split)
    manifest = {
        "schema_version": 1,
        "seed": config["seed"],
        "source_sha256": hashlib.sha256(Path(config["input_path"]).read_bytes()).hexdigest(),
        "counts": {
            "input": len(rows),
            "unique": len(clean),
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "labels": dict(Counter(r.label.value for r in clean)),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
