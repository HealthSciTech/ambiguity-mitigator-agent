from __future__ import annotations

import unittest
from types import SimpleNamespace

import pandas as pd

from openCHA.experiments.food_ambiguity.run_food_pomdp_sweep import (
    ALGORITHM_VERSION,
    final_user_prompt,
)
from openCHA.tasks.ambiguity.food_ambiguity_task import (
    FoodAmbiguityTask,
    _belief_init,
    _entropy,
    _extract_food_phrase,
    _ig_condition,
    _oracle_partition_answer,
    _valid_rephrased_question,
)


class FakeFoodAmbiguityTask(FoodAmbiguityTask):
    """Exercise the POMDP loop without a live Neo4j database."""

    def _find_risky_conditions(self, food_phrase: str):
        return [
            {"cid": "C_DIABETES", "name": "Type 2 Diabetes Mellitus"},
            {"cid": "C_PREGNANCY", "name": "Pregnancy"},
        ]

    def _find_safe_conditions(self, food_phrase: str):
        return set()

    def _resolve_condition(self, condition_text: str):
        if "secret_oracle" in condition_text.lower():
            return "C_PREGNANCY"
        if "pregnan" in condition_text.lower():
            return "C_PREGNANCY"
        if "diabet" in condition_text.lower():
            return "C_DIABETES"
        return None

    def _find_risk_evidence(self, food_phrase: str, patient_condition: str):
        return []

    def _query(self, cypher: str, **params):
        return []


class EmptyHypothesisFoodTask(FakeFoodAmbiguityTask):
    def _find_risky_conditions(self, food_phrase: str):
        return []


class FamilyPartitionFoodTask(FakeFoodAmbiguityTask):
    def _query(self, cypher: str, **params):
        if "member_cids" in cypher and "ConditionFamily" in cypher:
            return [
                {
                    "family_id": "F_DIABETES",
                    "family_name": "Diabetes Mellitus",
                    "member_cids": ["C_DIABETES"],
                },
                {
                    "family_id": "F_SPECIAL",
                    "family_name": "Special Population",
                    "member_cids": ["C_PREGNANCY"],
                },
            ]
        return []


class NineHypothesisFoodTask(FakeFoodAmbiguityTask):
    """Verify that a valid ninth clarification is not cut off."""

    def _find_risky_conditions(self, food_phrase: str):
        return [
            {
                "cid": f"C_{index:02d}",
                "name": f"Condition {index:02d}",
            }
            for index in range(1, 10)
        ]

    def _resolve_condition(self, condition_text: str):
        return "C_09"

    def _find_risk_evidence(self, food_phrase: str, patient_condition: str):
        return []

    def _query(self, cypher: str, **params):
        return []


class ScriptedInnerLLMResponses:
    def __init__(self):
        self.roles = []
        self.prompts = []

    def create(self, **kwargs):
        prompt = str(kwargs.get("input", ""))
        self.prompts.append(prompt)
        if "food-query ambiguity analyst" in prompt:
            self.roles.append("ambiguity_analysis")
            output = {
                "ambiguity_types": [
                    "ingredient_ambiguity",
                    "patient_context_ambiguity",
                ],
                "food_terms": ["sushi"],
                "missing_context": ["patient condition"],
                "multi_interpretation_needed": ["sushi"],
                "summary": "Ingredients and patient context require clarification.",
            }
            return SimpleNamespace(output_text=__import__("json").dumps(output))
        if "food-safety KG hypothesis set" in prompt:
            self.roles.append("kg_expansion")
            return SimpleNamespace(output_text=(
                '{"needs_expansion": false, "reason": "coherent KG set", '
                '"additional_terms": []}'
            ))
        if "Rephrase the medical condition name" in prompt:
            self.roles.append("question_rephrasing")
            condition = prompt.split("Condition:", 1)[-1].strip()
            return SimpleNamespace(
                output_text=f"Have you been diagnosed with {condition}?"
            )
        if "clinical evidence synthesiser" in prompt:
            self.roles.append("u_prime_synthesis")
            # Deliberately attempt to override symbolic fields. The task must
            # restore the authoritative audit fields and binary hint.
            return SimpleNamespace(output_text=(
                '{"presentation": "sushi query", '
                '"ambiguity_resolved": "condition clarified", '
                '"symbolic_binary_hint": "OKAY", '
                '"resolution_complete": false, '
                '"safety_question": "Is sushi safe?"}'
            ))
        raise AssertionError(f"Unexpected inner-LLM prompt: {prompt[:100]}")


class ScriptedInnerLLMClient:
    def __init__(self):
        self.responses = ScriptedInnerLLMResponses()


class FoodPOMDPOfflineTests(unittest.TestCase):
    def test_information_gain_uses_uniform_diagnosis_style_prior(self):
        hypotheses = [
            {"cid": "A", "name": "A"},
            {"cid": "B", "name": "B"},
        ]
        belief = _belief_init(hypotheses)
        self.assertEqual(belief, {"A": 0.5, "B": 0.5})
        self.assertAlmostEqual(_entropy(belief), 1.0)
        self.assertAlmostEqual(
            _ig_condition(hypotheses, belief, "A"), 1.0
        )

    def test_condition_oracle_drives_real_questions(self):
        task = FakeFoodAmbiguityTask(password="test-only")
        self.addCleanup(task._driver.close)
        result = task.run_benchmark_case(
            food_query="Can I eat sushi?",
            patient_context="pregnancy",
            ground_truth="pregnancy",
            openai_client=None,
            rephrase=False,
        )
        self.assertEqual(result["decision"], "NOT OKAY")
        self.assertTrue(result["resolution_complete"])
        self.assertNotIn("agent_state", result)
        self.assertGreater(result["turns"], 0)
        self.assertTrue(result["question_log"])
        self.assertEqual(
            result["confirmed_condition"].lower(), "pregnancy"
        )

    def test_family_partition_eliminates_multiple_hypothesis_branches(self):
        task = FamilyPartitionFoodTask(password="test-only")
        self.addCleanup(task._driver.close)
        result = task.run_benchmark_case(
            food_query="Can I eat sushi?",
            patient_context="pregnancy",
            ground_truth="not_okay",
            openai_client=None,
            rephrase=False,
        )
        self.assertEqual(
            result["question_log"][0]["question_type"],
            "condition_family",
        )
        self.assertEqual(result["question_log"][0]["answer"], False)
        self.assertEqual(result["question_log"][-1]["name"], "Pregnancy")
        self.assertEqual(result["decision"], "NOT OKAY")

    def test_exact_oracle_id_takes_precedence_over_fuzzy_text(self):
        conditions = [
            {
                "cid": "C_TYPE1",
                "name": "Type 1 Diabetes Mellitus",
            },
            {
                "cid": "C_TYPE2",
                "name": "Type 2 Diabetes Mellitus",
            },
        ]
        self.assertFalse(_oracle_partition_answer(
            yes_cids={"C_TYPE1"},
            ground_truth_cid="C_TYPE2",
            ground_truth_text="type 2 diabetes mellitus",
            all_conditions=conditions,
        ))
        self.assertTrue(_oracle_partition_answer(
            yes_cids={"C_TYPE2"},
            ground_truth_cid="C_TYPE2",
            ground_truth_text="type 2 diabetes mellitus",
            all_conditions=conditions,
        ))

    def test_clarification_can_continue_beyond_eight_turns(self):
        task = NineHypothesisFoodTask(password="test-only")
        self.addCleanup(task._driver.close)
        result = task.run_benchmark_case(
            food_query="Can I eat the test food?",
            patient_context="condition 09",
            ground_truth="not_okay",
            openai_client=None,
            rephrase=False,
        )
        self.assertEqual(result["turns"], 9)
        self.assertEqual(result["stop_reason"], "confirmed_risky")
        self.assertTrue(result["resolution_complete"])
        self.assertEqual(result["decision"], "NOT OKAY")

    def test_empty_hypothesis_space_is_limited_not_third_label(self):
        task = EmptyHypothesisFoodTask(password="test-only")
        self.addCleanup(task._driver.close)
        result = task.run_benchmark_case(
            food_query="Can I eat an unknown dish?",
            patient_context="pregnancy",
            ground_truth="pregnancy",
        )
        self.assertIsNone(result["decision"])
        self.assertFalse(result["resolution_complete"])
        self.assertNotIn("agent_state", result)
        self.assertEqual(result["stop_reason"], "no_hypotheses")

    def test_all_four_inner_llm_roles_are_present_and_bounded(self):
        task = FakeFoodAmbiguityTask(password="test-only")
        self.addCleanup(task._driver.close)
        client = ScriptedInnerLLMClient()
        result = task.run_benchmark_case(
            food_query="Can I eat sushi?",
            patient_context="SECRET_ORACLE_CONDITION",
            ground_truth="not_okay",
            openai_client=client,
            rephrase=True,
        )
        roles = client.responses.roles
        self.assertIn("ambiguity_analysis", roles)
        self.assertIn("kg_expansion", roles)
        self.assertIn("question_rephrasing", roles)
        self.assertIn("u_prime_synthesis", roles)
        self.assertEqual(
            result["ambiguity_report"]["analysis_source"], "inner_llm"
        )
        self.assertTrue(all(
            item["question_source"] == "symbolic_information_gain"
            for item in result["question_log"]
        ))
        self.assertTrue(all(
            item["question"].startswith("Have you been diagnosed with")
            for item in result["question_log"]
        ))
        self.assertEqual(result["decision"], "NOT OKAY")
        self.assertEqual(
            result["u_prime"]["symbolic_binary_hint"], "NOT OKAY"
        )
        self.assertTrue(result["u_prime"]["resolution_complete"])
        self.assertNotIn("agent_state", result["u_prime"])
        self.assertNotIn("symbolic_decision", result["u_prime"])
        self.assertNotIn(
            "SECRET_ORACLE_CONDITION",
            "\n".join(client.responses.prompts),
        )

    def test_final_prompt_does_not_include_hidden_patient_context(self):
        row = pd.Series({
            "patient_context": "SECRET_ORACLE_CONDITION",
            "clarified_query": (
                "Food query: Can I eat sushi?\n"
                "Clarification answers:\n  - Pregnancy: Yes"
            ),
            "resolution_complete": True,
            "symbolic_binary_hint": "NOT OKAY",
            "confirmed_condition": "Pregnancy",
            "family_name": "",
            "candidates_final": "[]",
            "risky_evidence": "[]",
            "safe_evidence": "[]",
            "food_properties": "[]",
            "u_prime_text": (
                "PRESENTATION: Can I eat sushi?\n"
                "CONFIRMED: Pregnancy\nRESOLUTION COMPLETE: True"
            ),
        })
        prompt = final_user_prompt(row)
        self.assertNotIn("SECRET_ORACLE_CONDITION", prompt)
        self.assertIn("CONFIRMED: Pregnancy", prompt)

    def test_algorithm_version_is_not_known_context(self):
        self.assertIn("pomdp", ALGORITHM_VERSION)
        self.assertNotIn("known-context", ALGORITHM_VERSION)

    def test_sushi_fallback_extraction_and_rephrase_validation(self):
        self.assertEqual(
            _extract_food_phrase(
                "Is it fine if I have sushi with raw fish?"
            ),
            "sushi with raw fish",
        )
        self.assertFalse(
            _valid_rephrased_question(
                "Have you?", "Gestational Diabetes Mellitus"
            )
        )
        self.assertFalse(
            _valid_rephrased_question(
                "Do you have type?", "Type 2 Diabetes Mellitus"
            )
        )
        self.assertTrue(
            _valid_rephrased_question(
                "Do you have high blood pressure?", "Hypertension"
            )
        )


if __name__ == "__main__":
    unittest.main()
