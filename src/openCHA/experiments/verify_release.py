"""Verify the byte integrity of the frozen reviewer release.

This command does not contact an API, Neo4j, UMLS, or USDA. It verifies every
file recorded in ``results/release_v1/release_manifest.json``. Manuscript
metrics are recomputed by the scripts under ``evaluation/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

THIS = Path(__file__).resolve()
REPO_ROOT = THIS.parents[3]
RELEASE_DIR = REPO_ROOT / "results" / "release_v1"
MANIFEST_PATH = RELEASE_DIR / "release_manifest.json"
METRICS_PATH = RELEASE_DIR / "metrics_recomputed.csv"
LOOKUP_PATH = (
    REPO_ROOT / "src" / "openCHA" / "data" / "symptom_diagnosis"
    / "diagnosis_lookup_release_v1.csv"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_artifacts() -> list[Path]:
    return sorted(
        path for path in RELEASE_DIR.rglob("*")
        if path.is_file()
        and path.name not in {"release_manifest.json", ".DS_Store"}
    )


def build_manifest() -> dict[str, object]:
    artifacts = {}
    for path in release_artifacts():
        relative = path.relative_to(RELEASE_DIR).as_posix()
        artifacts[relative] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return {
        "format_version": 1,
        "scope": (
            "Frozen release artifacts. The manifest excludes itself; "
            "integrity is anchored by the repository commit."
        ),
        "artifacts": artifacts,
    }


def write_manifest() -> None:
    payload = build_manifest()
    MANIFEST_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {len(payload['artifacts'])} artifact hashes to "
        f"{MANIFEST_PATH}"
    )


def primary_files() -> tuple[list[Path], list[Path]]:
    diagnostic = sorted(
        path for path in
        (RELEASE_DIR / "diagnostic_ambiguity_task").glob("*__*.csv")
        if path.name != "combined_all.csv"
    )
    food = sorted(
        path for path in
        (RELEASE_DIR / "food_safety_task").glob("*__*.csv")
        if path.name != "combined_all.csv"
    )
    return diagnostic, food


def verify() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Release manifest not found: {MANIFEST_PATH}"
        )
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = manifest.get("artifacts", {})
    actual_paths = {
        path.relative_to(RELEASE_DIR).as_posix(): path
        for path in release_artifacts()
    }
    if set(expected) != set(actual_paths):
        missing = sorted(set(expected) - set(actual_paths))
        untracked = sorted(set(actual_paths) - set(expected))
        raise ValueError(
            "Release artifact set changed. "
            f"Missing={missing}; untracked={untracked}"
        )

    for relative, metadata in expected.items():
        path = actual_paths[relative]
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        if actual_size != metadata["bytes"] or actual_hash != metadata["sha256"]:
            raise ValueError(
                f"Integrity failure for {relative}: "
                f"bytes={actual_size}, sha256={actual_hash}"
            )

    diagnostic, food = primary_files()
    if len(diagnostic) != 15 or len(food) != 15:
        raise ValueError(
            "Expected 15 diagnosis and 15 food primary result files; "
            f"found {len(diagnostic)} and {len(food)}."
        )
    print(
        "PASS: release hashes and the 30 canonical full-test result files "
        "match the manifest."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help=(
            "Maintainer operation: replace release_manifest.json with hashes "
            "of the current release files before verification."
        ),
    )
    args = parser.parse_args()
    if args.update_manifest:
        write_manifest()
    verify()


if __name__ == "__main__":
    main()
