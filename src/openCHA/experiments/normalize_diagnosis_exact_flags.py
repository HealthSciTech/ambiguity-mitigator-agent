"""Normalize stored diagnosis exact-match flags in frozen release outputs.

The published evaluation defines an exact match as case-insensitive,
whitespace-trimmed diagnosis-name equality.  This maintainer utility applies
that same definition to the row-level ``top1_exact_match`` and
``top5_exact_match`` fields without changing predictions, labels, rankings,
or any other result column.

By default the command audits the files and makes no changes.  Pass ``--apply``
to update the ten Basic/RaR release CSVs.  Agent files are intentionally left
untouched because their stored flags already use the published definition.
"""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path


THIS = Path(__file__).resolve()
REPO_ROOT = THIS.parents[3]
DEFAULT_RELEASE_DIR = (
    REPO_ROOT / "results" / "release_v1" / "diagnostic_ambiguity_task"
)


def normalized(value: object) -> str:
    return str(value or "").strip().casefold()


def same(left: object, right: object) -> bool:
    left_norm = normalized(left)
    return bool(left_norm) and left_norm == normalized(right)


def expected_flags(row: dict[str, str]) -> tuple[str, str]:
    gold = row.get("ground_truth")
    top1 = same(row.get("prediction_top1"), gold)
    top5 = any(
        same(row.get(f"prediction_top5_{index}"), gold)
        for index in range(1, 6)
    )
    return str(int(top1)), str(int(top5))


def target_files(release_dir: Path) -> list[Path]:
    return sorted(
        path
        for pattern in ("*__basic.csv", "*__rar.csv")
        for path in release_dir.glob(pattern)
    )


def process(path: Path, apply: bool) -> tuple[int, int]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header: {path}")
        required = {
            "ground_truth", "prediction_top1", "top1_exact_match",
            "top5_exact_match",
            *(f"prediction_top5_{index}" for index in range(1, 6)),
        }
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        rows = list(reader)
        fieldnames = reader.fieldnames

    top1_changes = 0
    top5_changes = 0
    for row in rows:
        expected_top1, expected_top5 = expected_flags(row)
        top1_changes += row["top1_exact_match"] != expected_top1
        top5_changes += row["top5_exact_match"] != expected_top5
        row["top1_exact_match"] = expected_top1
        row["top5_exact_match"] = expected_top5

    if apply and (top1_changes or top5_changes):
        with tempfile.NamedTemporaryFile(
            "w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    return top1_changes, top5_changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=DEFAULT_RELEASE_DIR,
        help="Directory containing the 15 primary diagnosis release CSVs.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write corrected flags. Without this option, audit only.",
    )
    args = parser.parse_args()

    files = target_files(args.release_dir)
    if len(files) != 10:
        raise FileNotFoundError(
            f"Expected 10 Basic/RaR files under {args.release_dir}; "
            f"found {len(files)}."
        )

    total_top1 = 0
    total_top5 = 0
    for path in files:
        top1_changes, top5_changes = process(path, apply=args.apply)
        total_top1 += top1_changes
        total_top5 += top5_changes
        print(
            f"{path.name}: top1={top1_changes}, top5={top5_changes}"
        )

    action = "Corrected" if args.apply else "Found"
    print(
        f"{action} {total_top1} Top-1 and {total_top5} Top-5 flag "
        f"disagreements across {len(files)} files."
    )


if __name__ == "__main__":
    main()
