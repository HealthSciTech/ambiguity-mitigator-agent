from __future__ import annotations

import unittest

from openCHA.experiments.food_ambiguity import run_food_pomdp_sweep as runner


class FoodFinalSweepTests(unittest.TestCase):
    def test_all_comparison_models_are_configured(self) -> None:
        self.assertEqual(
            set(runner.MODELS),
            {"gpt5", "claude", "gemini", "llama", "mistral"},
        )
        for config in runner.MODELS.values():
            self.assertTrue(config["model_env"])
            self.assertTrue(config["default_model_id"])
            self.assertTrue(config["provider"])
            self.assertTrue(config["out"].endswith("__pomdp.csv"))

    def test_reported_algorithm_is_condition_elicitation(self) -> None:
        self.assertEqual(
            runner.ALGORITHM_VERSION,
            "food-agentic-pomdp-v4-shared-stopping",
        )
        self.assertIn("agentic_pomdp_v4", str(runner.OUT_DIR))

    def test_prompt_hash_is_stable_shape(self) -> None:
        digest = runner._prompt_sha256()
        self.assertEqual(len(digest), 64)
        self.assertTrue(all(character in "0123456789abcdef" for character in digest))


if __name__ == "__main__":
    unittest.main()
