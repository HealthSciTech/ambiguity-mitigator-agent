from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from openCHA.tasks.ambiguity.diagnostic_ambiguity_task import (  # noqa: E402
    DiagnosticAmbiguityTask,
    _belief_update,
    _entropy_from_probs,
    _ig_from_belief,
)


class DiagnosticLogicTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = [
            {"cui": "D1", "all_sym": {"S1"}, "score": 2.0},
            {"cui": "D2", "all_sym": set(), "score": 1.0},
        ]

    def test_entropy_uses_normalized_weights(self) -> None:
        self.assertAlmostEqual(_entropy_from_probs([0.5, 0.5]), 1.0)
        self.assertAlmostEqual(_entropy_from_probs([1.0, 0.0]), 0.0)

    def test_information_gain_for_perfect_split(self) -> None:
        belief = {"D1": 0.5, "D2": 0.5}
        self.assertAlmostEqual(
            _ig_from_belief(self.candidates, belief, "S1"), 1.0
        )

    def test_belief_update_is_deterministic_elimination(self) -> None:
        belief = {"D1": 0.5, "D2": 0.5}
        self.assertEqual(
            _belief_update(belief, self.candidates, "S1", True),
            {"D1": 1.0},
        )
        self.assertEqual(
            _belief_update(belief, self.candidates, "S1", False),
            {"D2": 1.0},
        )

    def test_controller_compatibility_methods_exist(self) -> None:
        for name in (
            "_expand_full_symptom_cuis",
            "_score_question_pool",
            "_posterior_ranked_candidates",
        ):
            self.assertTrue(hasattr(DiagnosticAmbiguityTask, name), name)


if __name__ == "__main__":
    unittest.main()

