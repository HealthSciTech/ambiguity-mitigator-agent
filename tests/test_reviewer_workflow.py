from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class ReviewerWorkflowTests(unittest.TestCase):
    def environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(REPO_ROOT / "src")
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        return environment

    def test_diagnostic_dry_run_needs_no_credentials(self) -> None:
        environment = self.environment()
        environment.pop("OPENAI_API_KEY", None)
        environment.pop("NEO4J_PASSWORD", None)
        runner = (
            REPO_ROOT / "src" / "openCHA" / "experiments"
            / "diagnostic_ambiguity" / "run_diagnostic_agent.py"
        )
        completed = subprocess.run(
            [sys.executable, str(runner), "--dry-run"],
            cwd=REPO_ROOT,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("no API or Neo4j connection was made", completed.stdout)

    def test_foodkg_import_dry_run_needs_no_credentials(self) -> None:
        environment = self.environment()
        environment.pop("NEO4J_PASSWORD", None)
        importer = (
            REPO_ROOT / "src" / "openCHA" / "knowledge_graphs"
            / "foodkg" / "scripts" / "import_foodkg_to_neo4j.py"
        )
        completed = subprocess.run(
            [sys.executable, str(importer), "--dry-run"],
            cwd=REPO_ROOT,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("no Neo4j connection was made", completed.stdout)

    def test_release_only_entry_point(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "reproduce_results.py"),
                "--release-only",
                "--allow-partial",
            ],
            cwd=REPO_ROOT,
            env=self.environment(),
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("PRE-RELEASE CHECK PASSED", completed.stdout)
        self.assertIn("B1 dx: 15000 run rows, 30 entropy rows", completed.stdout)


if __name__ == "__main__":
    unittest.main()
