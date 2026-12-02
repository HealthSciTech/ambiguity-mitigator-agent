#!/usr/bin/env python3
"""Run the reviewer-facing reproducibility checks.

Default mode verifies frozen bytes, recomputes the manuscript analyses, runs
offline tests, validates both experiment entry points without network calls,
and rebuilds the lightweight FoodSafetyKG smoke-test graph.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
PYTHON = sys.executable
EXPECTED_FOODKG_NODES = 714
EXPECTED_FOODKG_EDGES = 5016


def run(label: str, command: list[str], cwd: Path = ROOT) -> None:
    print(f"\n[{label}]", flush=True)
    print("$ " + " ".join(command), flush=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SRC)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(command, cwd=cwd, env=environment, check=True)


def csv_row_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def rebuild_foodkg() -> None:
    source = SRC / "openCHA" / "knowledge_graphs" / "foodkg"
    with tempfile.TemporaryDirectory(prefix="ambiguity-foodkg-") as temporary:
        target = Path(temporary) / "foodkg"
        shutil.copytree(source, target)
        run(
            "6d/6 Build FoodSafetyKG smoke-test graph",
            [
                PYTHON,
                str(target / "scripts" / "build_foodkg_general.py"),
                "--root",
                str(target),
                "--no-usda",
                "--no-umls",
            ],
            cwd=target,
        )
        run(
            "6d/6 Validate FoodSafetyKG smoke-test import plan",
            [
                PYTHON,
                str(target / "scripts" / "import_foodkg_to_neo4j.py"),
                "--dry-run",
            ],
            cwd=target,
        )
        node_count = sum(
            csv_row_count(path)
            for path in sorted((target / "out" / "nodes").glob("*.csv"))
        )
        edge_count = sum(
            csv_row_count(path)
            for path in sorted((target / "out" / "edges").glob("*.csv"))
        )
        if (node_count, edge_count) != (
            EXPECTED_FOODKG_NODES,
            EXPECTED_FOODKG_EDGES,
        ):
            raise RuntimeError(
                "FoodSafetyKG count mismatch: "
                f"found {node_count} nodes/{edge_count} edges; expected "
                f"{EXPECTED_FOODKG_NODES}/{EXPECTED_FOODKG_EDGES}."
            )
        print(
            "FoodSafetyKG counts match: "
            f"{node_count} nodes, {edge_count} edges."
        )


def verify_release() -> None:
    run(
        "1/6 Verify frozen release hashes",
        [
            PYTHON,
            str(
                SRC / "openCHA" / "experiments" / "verify_release.py"
            ),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the frozen results and validate the executable "
            "reviewer workflow without API or Neo4j calls."
        )
    )
    parser.add_argument(
        "--release-only",
        action="store_true",
        help="Only verify release hashes and exact metrics.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Audit available uncertainty fields for a review pre-release "
            "while the Table 3 category assignments and corrected Table 4 "
            "Basic/RaR probes are pending."
        ),
    )
    args = parser.parse_args()

    if sys.version_info < (3, 11):
        raise RuntimeError(
            f"Python 3.11 or newer is required; found {sys.version.split()[0]}"
        )

    verify_release()
    run(
        "2/6 Recompute full-test tables",
        [PYTHON, str(ROOT / "evaluation" / "evaluate_final_report.py")],
    )
    run(
        "3/6 Recompute overall Recall@5",
        [PYTHON, str(ROOT / "evaluation" / "recall5_overall.py")],
    )
    entropy_command = [
        PYTHON,
        str(ROOT / "evaluation" / "uncertainty_entropy.py"),
    ]
    if args.allow_partial:
        entropy_command.append("--allow-partial")
    run(
        "4/6 Recompute repeated-generation entropy",
        entropy_command,
    )
    run(
        "5/6 Recompute between-model variation",
        [PYTHON, str(ROOT / "evaluation" / "table5_between_model_variation.py")],
    )
    if args.release_only:
        label = (
            "PRE-RELEASE CHECK PASSED (available frozen analyses)"
            if args.allow_partial
            else "REPRODUCTION CHECK PASSED (frozen analyses)"
        )
        print(f"\n{label}")
        return

    run(
        "6a/6 Run offline unit and integrity tests",
        [
            PYTHON,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-v",
        ],
    )
    run(
        "6b/6 Validate diagnosis experiment plan",
        [
            PYTHON,
            str(
                SRC / "openCHA" / "experiments"
                / "diagnostic_ambiguity" / "run_diagnostic_agent.py"
            ),
            "--dry-run",
        ],
    )
    run(
        "6c/6 Validate food experiment entry point",
        [
            PYTHON,
            str(
                SRC / "openCHA" / "experiments"
                / "food_ambiguity" / "run_food_pomdp_sweep.py"
            ),
            "--help",
        ],
    )
    rebuild_foodkg()

    print("\n" + "=" * 72)
    print(
        "PRE-RELEASE CHECK PASSED"
        if args.allow_partial
        else "REPRODUCTION CHECK PASSED"
    )
    print("- Frozen release hashes match.")
    if args.allow_partial:
        print("- Available manuscript analyses were recomputed.")
        print("- Pending uncertainty artifacts are disclosed in the README.")
    else:
        print("- Manuscript tables and between-model variation were recomputed.")
    print("- Offline tests pass.")
    print("- Diagnosis and food experiment configurations are valid.")
    print(
        f"- Development FoodSafetyKG smoke test matches "
        f"{EXPECTED_FOODKG_NODES} nodes and {EXPECTED_FOODKG_EDGES} edges."
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
