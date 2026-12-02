from __future__ import annotations

import csv
import hashlib
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = (
    REPO_ROOT / "src" / "openCHA" / "experiments" / "evaluate_release.py"
)
SPEC = importlib.util.spec_from_file_location("evaluate_release", EVALUATOR)
assert SPEC and SPEC.loader
evaluate_release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate_release)


class ReleaseIntegrityTests(unittest.TestCase):
    def test_diagnosis_release_dimensions_and_literal_exact(self) -> None:
        path = (
            REPO_ROOT / "results" / "release_v1"
            / "diagnostic_ambiguity_task" / "gpt-5.5__basic.csv"
        )
        metrics = evaluate_release.diagnosis_metrics(path)
        self.assertEqual(metrics["n_total"], 1034)
        self.assertEqual(metrics["stored_exact_disagreement_n"], 0)
        self.assertEqual(metrics["stored_top5_exact_disagreement_n"], 0)
        self.assertAlmostEqual(
            metrics["exact_at_1_overall"], 17 / 1034
        )

    def test_all_primary_diagnosis_exact_flags_are_literal(self) -> None:
        directory = (
            REPO_ROOT / "results" / "release_v1"
            / "diagnostic_ambiguity_task"
        )
        paths = sorted(directory.glob("*__*.csv"))
        self.assertEqual(len(paths), 15)
        for path in paths:
            metrics = evaluate_release.diagnosis_metrics(path)
            self.assertEqual(metrics["stored_exact_disagreement_n"], 0)
            self.assertEqual(
                metrics["stored_top5_exact_disagreement_n"], 0
            )

    def test_food_positive_class_is_not_ok(self) -> None:
        path = (
            REPO_ROOT / "results" / "release_v1" / "metrics"
            / "table2_food_full.csv"
        )
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        metrics = next(
            row for row in rows
            if row["model"] == "GPT-5.5" and row["method"] == "agentic"
        )
        self.assertEqual(int(metrics["n"]), 487)
        self.assertEqual(int(metrics["n_pos"]), 186)
        self.assertEqual(int(metrics["tp"]), 172)
        self.assertEqual(int(metrics["tn"]), 263)
        self.assertEqual(int(metrics["fp"]), 38)
        self.assertEqual(int(metrics["fn"]), 14)
        self.assertEqual(int(metrics["gt_drift_n"]), 1)
        self.assertAlmostEqual(float(metrics["accuracy"]), 89.3)

    def test_mistral_uncertainty_source_hits_are_preserved(self) -> None:
        path = (
            REPO_ROOT / "results" / "release_v1"
            / "diagnostic_ambiguity_task" / "uncertainty"
            / "mistral-large__agentic_uncertainty.csv"
        )
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1000)
        self.assertEqual(
            sum(
                evaluate_release.stored_bool(row["top1_hit"])
                for row in rows
            ),
            1000,
        )
        self.assertEqual(
            sum(
                evaluate_release.stored_bool(row["top5_hit"])
                for row in rows
            ),
            1000,
        )
        generated = (
            REPO_ROOT / "results" / "release_v1" / "metrics"
            / "table3_diagnosis_uncertainty.csv"
        )
        with generated.open(newline="", encoding="utf-8") as handle:
            fieldnames = csv.DictReader(handle).fieldnames or []
        self.assertIn("top1_hit", fieldnames)
        self.assertIn("top5_hit", fieldnames)

    def test_diagnosis_uncertainty_schema_uses_source_hit_names(self) -> None:
        directory = (
            REPO_ROOT / "results" / "release_v1"
            / "diagnostic_ambiguity_task" / "uncertainty"
        )
        paths = sorted(directory.glob("*__agentic_uncertainty.csv"))
        self.assertEqual(len(paths), 5)
        for path in paths:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                fieldnames = csv.DictReader(handle).fieldnames or []
            self.assertIn("top1_hit", fieldnames)
            self.assertIn("top5_hit", fieldnames)
            self.assertNotIn("top1_exact_match", fieldnames)
            self.assertNotIn("top5_exact_match", fieldnames)

    def test_frozen_known_context_stage_a(self) -> None:
        path = (
            REPO_ROOT / "results" / "release_v1" / "food_safety_task"
            / "provenance" / "stage_a_known_context.csv"
        )
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "4ec8d24baac20d8d541c7ec097d8c67dd8d721467717b5eb75eaee73c07d44ca",
        )

    def test_lookup_discloses_unverified_provenance(self) -> None:
        path = (
            REPO_ROOT / "src" / "openCHA" / "data"
            / "symptom_diagnosis" / "diagnosis_lookup_release_v1.csv"
        )
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertGreater(len(rows), 1000)
        self.assertTrue(
            all(row["independently_verified"] == "false" for row in rows)
        )
        self.assertTrue(
            all(
                row["provenance"] == "UMLS_2025AA_author_checked"
                for row in rows
            )
        )
        self.assertEqual(
            {row["category"] for row in rows},
            {
                "Upper Respiratory Infection",
                "Lower Respiratory",
                "Cardiovascular",
                "Urinary Tract",
                "Neurological/Psychiatric",
                "Endocrine/Metabolic",
                "Musculoskeletal",
                "Dermatological",
                "Haematological",
                "Dental",
                "Other",
            },
        )

    def test_release_manifest_and_metrics_verify(self) -> None:
        verifier = (
            REPO_ROOT / "src" / "openCHA" / "experiments"
            / "verify_release.py"
        )
        completed = subprocess.run(
            [sys.executable, str(verifier)],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("PASS:", completed.stdout)

    def test_active_code_has_no_example_password(self) -> None:
        roots = [
            REPO_ROOT / "src" / "openCHA" / "tasks" / "ambiguity",
            REPO_ROOT / "src" / "openCHA" / "experiments"
            / "diagnostic_ambiguity",
            REPO_ROOT / "src" / "openCHA" / "experiments"
            / "food_ambiguity",
        ]
        offenders = []
        for root in roots:
            for path in root.rglob("*.py"):
                if "legacy" in path.parts:
                    continue
                if "12345678" in path.read_text(encoding="utf-8"):
                    offenders.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
