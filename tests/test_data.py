import json
from pathlib import Path

import yaml

from fintone.data import fingerprint, prepare


def test_fingerprint_normalizes_punctuation() -> None:
    assert fingerprint("Revenue grew 10%!") == fingerprint("revenue grew 10")


def test_prepare_has_disjoint_groups(tmp_path: Path) -> None:
    source = Path("data/raw/sample.jsonl").resolve()
    config = tmp_path / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "input_path": source.as_posix(),
                "output_dir": (tmp_path / "out").as_posix(),
                "seed": 42,
                "train_fraction": 0.7,
                "validation_fraction": 0.15,
                "test_fraction": 0.15,
                "min_chars": 12,
                "max_chars": 3000,
                "allowed_licenses": ["synthetic-demo"],
            }
        )
    )
    manifest = prepare(config)
    assert sum(manifest["counts"][key] for key in ("train", "validation", "test")) == 18
    groups = []
    for split in ("train", "validation", "test"):
        rows = [
            json.loads(line)
            for line in (tmp_path / "out" / f"{split}.jsonl").read_text().splitlines()
        ]
        groups.append({(row["issuer_id"], row["source_id"]) for row in rows})
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
