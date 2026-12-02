"""Rename diagnosis uncertainty source-hit columns without changing values."""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path


THIS = Path(__file__).resolve()
REPO_ROOT = THIS.parents[3]
DEFAULT_DIR = (
    REPO_ROOT / "results" / "release_v1"
    / "diagnostic_ambiguity_task" / "uncertainty"
)
RENAMES = {
    "top1_exact_match": "top1_hit",
    "top5_exact_match": "top5_hit",
}


def rename(path: Path) -> bool:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header: {path}")
        rows = list(reader)
        fieldnames = reader.fieldnames

    if set(RENAMES.values()).issubset(fieldnames):
        return False
    if not set(RENAMES).issubset(fieldnames):
        raise ValueError(f"Unexpected uncertainty schema: {path}")

    new_fields = [RENAMES.get(field, field) for field in fieldnames]
    new_rows = []
    for row in rows:
        new_rows.append({RENAMES.get(key, key): value for key, value in row.items()})

    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=new_fields)
        writer.writeheader()
        writer.writerows(new_rows)
    temporary.replace(path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uncertainty-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    paths = sorted(args.uncertainty_dir.glob("*__agentic_uncertainty.csv"))
    if len(paths) != 5:
        raise FileNotFoundError(f"Expected five Agent files; found {len(paths)}")
    changed = sum(rename(path) for path in paths)
    print(f"Diagnosis uncertainty schema ready: {changed} file(s) renamed.")


if __name__ == "__main__":
    main()
