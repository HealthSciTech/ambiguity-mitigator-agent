# src/openCHA/tasks/ambiguity/food_ambiguity_task.py
"""Food-safety POMDP for dietary ambiguity.

The implementation mirrors the symptom-diagnosis experiment at the algorithm
level: a uniform initial belief, information-gain question selection,
deterministic belief elimination, explicit stopping, and a binary final model.

Architecture mirrors DiagnosticAmbiguityTask:
  Symptom task: symptoms known → diagnosis unknown → ask about symptoms
  Food benchmark:
                food known → patient condition latent → ask about conditions
  Food live tool:
                the same questions are answered interactively by the user.

For benchmark evaluation only, ``patient_context`` supplies simulated answers
to clarification questions. It is not exposed to hypothesis construction,
question selection, or the final model.

POMDP:
  State:     patient's health conditions (latent)
  Hypotheses H: conditions the food is RISKY_FOR (from KG)
  Questions: condition-family partitions, then leaf conditions
  Oracle:    patient_context column (ground-truth condition)
  Final decision: NOT OKAY or OKAY (produced by Stage B)
  Audit status:   resolution_complete plus stop_reason

Stopping conditions (parameter-free, mirrors Algorithm 1):
  Condition 1: max(b) > 1 - delta
  Condition 2: IG(v*) = 0

Inner-LLM roles parallel the diagnosis agent:
  Phase 1A: identify food-specific ambiguity and visible KG search terms
  Phase 1B: construct H(0) through KG retrieval
  Phase 1C: decide once whether H(0) needs KG-grounded expansion
  Phase 2:  rephrase the symbolic POMDP-selected questions only
  Phase 3:  synthesize the structured evidence bundle u'

All question selection, belief updates, stopping, state assignment, and
symbolic decisions remain deterministic. The final model is called separately
by ``run_food_pomdp_sweep.py`` using u' and KG evidence.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any, ClassVar, Dict, List, Optional, Set, Tuple

from neo4j import GraphDatabase
from pydantic import PrivateAttr

from ..task import BaseTask


# ─────────────────────────────────────────────────────────────────
# Constants — mirrors DiagnosticAmbiguityTask
# ─────────────────────────────────────────────────────────────────

TOPK_CONDITIONS  = 50       # retrieve up to 50 from KG — was 12, which
                             # silently excluded lower-prevalence-but-valid
                             # conditions (e.g. Pregnancy, scored below
                             # Diabetes/Hypertension) before the agent ever
                             # saw them. 45 was the largest real RISKY_FOR
                             # count observed (sushi); 50 covers that with
                             # margin without returning the entire KG.
TOPK_ASK         = 10       # retained for backward-compatible imports only;
                             # the active POMDP does not truncate hypotheses
                             # or impose a numeric clarification-turn cap.
DELTA            = 0.05     # Howard (1966) VOI threshold: act when P > 1-δ
DEFAULT_EPSILON = 0.01
DEFAULT_T_MAX   = 5


# ─────────────────────────────────────────────────────────────────
# Condition surface normalization
# Maps dataset patient_context strings → canonical condition names
# ─────────────────────────────────────────────────────────────────

CONDITION_NORMALIZE: Dict[str, str] = {
    "diabetes":                              "type 2 diabetes mellitus",
    "type 2 diabetes":                       "type 2 diabetes mellitus",
    "type 1 diabetes":                       "type 1 diabetes mellitus",
    "gestational diabetes":                  "gestational diabetes mellitus",
    "pre-diabetes":                          "prediabetes",
    "pre diabetes":                          "prediabetes",
    "acid reflux":                           "gastroesophageal reflux disease",
    "gerd":                                  "gastroesophageal reflux disease",
    "reflux":                                "gastroesophageal reflux disease",
    "ibs":                                   "irritable bowel syndrome",
    "high blood pressure":                   "hypertension",
    "high cholesterol":                      "hypercholesterolemia",
    "kidney disease":                        "chronic kidney disease",
    "ckd":                                   "chronic kidney disease",
    "heart disease":                         "coronary artery disease",
    "cardiovascular disease":               "coronary artery disease",
    "heart failure":                         "congestive heart failure",
    "chf":                                   "congestive heart failure",
    "afib":                                  "atrial fibrillation",
    "liver disease":                         "liver disease",
    "gluten intolerance":                    "non-celiac gluten sensitivity",
    "celiac":                                "celiac disease",
    "lactose intolerance":                   "lactose intolerance",
    "peanut allergy":                        "peanut allergy",
    "tree nut allergy":                      "tree nut allergy",
    "shellfish allergy":                     "shellfish allergy",
    "hypothyroidism":                        "hypothyroidism",
    "hyperthyroidism":                       "hyperthyroidism",
    "gout":                                  "gout",
    "crohn s disease":                       "crohn's disease",
    "crohn's disease":                       "crohn's disease",
    "ulcerative colitis":                    "ulcerative colitis",
    "no restrictions":                       "no restrictions",
    "healthy":                               "no restrictions",
}

GARBAGE_FOOD_TERMS: Set[str] = {
    "it", "this", "that", "food", "meal", "dish", "something",
    "it fine", "it safe", "it okay", "it healthy", "is it",
    "would it", "fine", "safe", "okay", "healthy", "good", "bad",
    "a problem", "my condition",
}


def _norm_condition(text: str) -> str:
    if not text:
        return ""
    t = re.sub(r"\s+", " ", text.strip().lower())
    return CONDITION_NORMALIZE.get(t, t)


def _norm_food(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


def _condition_matches(left: str, right: str) -> bool:
    """Return True when two condition surfaces resolve to the same concept."""
    a = _norm_condition(left)
    b = _norm_condition(right)
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    groups = (
        {"diabetes mellitus", "type 1 diabetes mellitus",
         "type 2 diabetes mellitus", "diabetes"},
        {"gastroesophageal reflux disease", "gerd", "acid reflux"},
        {"chronic kidney disease", "kidney disease"},
        {"coronary artery disease", "cardiovascular disease", "heart disease"},
        {"non-celiac gluten sensitivity", "gluten intolerance"},
    )
    return any(a in group and b in group for group in groups)


def _uniform_entropy(n: int) -> float:
    # Kept only for the garbage-phrase early-exit path, where no
    # hypothesis set exists yet. NOT used inside the POMDP loop below —
    # see _entropy(). Using log2(n) there is only correct while belief is
    # exactly uniform; the diagnostic-task POMDP (ambiguity_pomdp.py)
    # documents this exact bug as [BUG FIXED] and this file had not yet
    # received the same fix.
    return math.log2(n) if n > 1 else 0.0


def _entropy(belief: Dict[str, float]) -> float:
    """
    Shannon entropy H(b) of the ACTUAL belief distribution.
    Mirrors _entropy() in ambiguity_pomdp.py (diagnostic task) — this is
    the fix that file's docstring calls Eq. 4 [BUG FIXED]. Using this
    instead of log2(n) matters once belief is weighted by KG evidence
    strength rather than uniform (see _belief_init below).
    """
    total = 0.0
    for p in belief.values():
        if p > 1e-12:
            total -= p * math.log2(p)
    return total


def _parse_llm_json(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)


# ─────────────────────────────────────────────────────────────────
# Belief state helpers (mirrors diagnostic task)
# ─────────────────────────────────────────────────────────────────

def _belief_init(conditions: List[Dict]) -> Dict[str, float]:
    """
    Uniform prior belief over hypothesis conditions (Eq. 1, uniform case).

    Mirrors the diagnostic POMDP (ambiguity_pomdp.py) which uses 1/n.
    The weighted-prior variant (priority × prevalence) was tried but caused
    question-ordering bias: high-prevalence conditions (diabetes prevalence=10)
    were always asked first, even when the food was risky for a lower-prevalence
    condition (GERD=7, allergy=3). Weighted leaf ordering can miss a valid
    lower-prevalence condition before the fixed turn cap. A uniform prior plus
    KG family-partition questions lets information gain narrow several
    hypotheses at once, matching the diagnostic task's partitioning behavior.
    """
    n = len(conditions)
    if n == 0:
        return {}
    p = 1.0 / n
    return {c["cid"]: p for c in conditions}


def _belief_update(
    belief: Dict[str, float],
    conditions: List[Dict],
    asked_cid: str,
    answer: bool,
) -> Dict[str, float]:
    """
    Bayesian update after patient answers whether they have a condition.

    If answer=YES → patient has condition → food is RISKY → collapse
    If answer=NO  → remove condition from hypothesis set
    """
    if not belief:
        return belief

    new_belief = {}
    for c in conditions:
        cid = c["cid"]
        if cid not in belief:
            continue
        if cid == asked_cid:
            if answer:
                # Patient confirmed → collapse belief to this condition
                new_belief[cid] = 1.0
            # If NO → remove (don't add to new_belief)
        else:
            if not answer:
                # Patient denied asked_cid → redistribute its probability
                new_belief[cid] = belief[cid]
            else:
                # Patient confirmed asked_cid → all others get 0
                pass

    # Normalize
    total = sum(new_belief.values())
    if total > 0:
        return {k: v / total for k, v in new_belief.items()}
    return new_belief


def _belief_update_partition(
    belief: Dict[str, float],
    yes_cids: Set[str],
    answer: bool,
) -> Dict[str, float]:
    """Bayesian elimination for a question covering one or more hypotheses."""
    kept = {
        cid: probability
        for cid, probability in belief.items()
        if (cid in yes_cids) == answer
    }
    total = sum(kept.values())
    if total <= 0:
        return {}
    return {cid: probability / total for cid, probability in kept.items()}


def _ig_condition(conditions: List[Dict], belief: Dict[str, float], asked_cid: str) -> float:
    """
    Expected information gain of asking about asked_cid.
    Mirrors _ig() from ambiguity_pomdp.py (diagnostic task) — uses the
    ACTUAL belief distribution, not log2(n) assuming uniformity.

    Previously this used _uniform_entropy(len(...)) on hypothesis
    *counts*, which is only correct while belief happens to be uniform.
    With the weighted prior in _belief_init above, belief is not
    uniform in general, so this was silently wrong for any condition
    set where the KG's priority/prevalence signal differs across
    candidates — the same class of bug ambiguity_pomdp.py's docstring
    documents fixing for the diagnostic task (Eq. 5 [BUG FIXED]).

    h_yes: patient confirms asked_cid -> belief collapses to certainty
           on that single hypothesis (entropy 0 by construction).
    h_no:  patient denies asked_cid -> remaining hypotheses, belief
           renormalized over their current masses.
    """
    if len(conditions) <= 1:
        return 0.0

    h_yes = [c for c in conditions if c["cid"] == asked_cid]
    h_no  = [c for c in conditions if c["cid"] != asked_cid]

    p_yes = belief.get(asked_cid, 0.0)
    p_no  = 1.0 - p_yes

    def cond_entropy(subset, weight):
        if weight < 1e-12 or not subset:
            return 0.0
        b = {c["cid"]: belief.get(c["cid"], 0.0) / weight for c in subset}
        return _entropy(b)

    h_current = _entropy(belief)
    h_after   = p_yes * cond_entropy(h_yes, p_yes) + p_no * cond_entropy(h_no, p_no)
    return max(0.0, h_current - h_after)


def _ig_partition(
    belief: Dict[str, float], yes_cids: Set[str]
) -> float:
    """Expected information gain for a binary partition of H."""
    active = set(belief)
    yes = active.intersection(yes_cids)
    no = active.difference(yes)
    if not yes or not no:
        return 0.0

    p_yes = sum(belief[cid] for cid in yes)
    p_no = sum(belief[cid] for cid in no)
    h_after = (
        p_yes * _entropy({cid: belief[cid] / p_yes for cid in yes})
        + p_no * _entropy({cid: belief[cid] / p_no for cid in no})
    )
    return max(0.0, _entropy(belief) - h_after)


def _max_belief(belief: Dict[str, float]) -> float:
    return max(belief.values()) if belief else 0.0


def _top_belief_cid(belief: Dict[str, float]) -> Optional[str]:
    return max(belief, key=belief.get) if belief else None


# ─────────────────────────────────────────────────────────────────
# Neo4j Cypher queries
# ─────────────────────────────────────────────────────────────────

# Find conditions food is RISKY_FOR via shortcut edges
CY_FOOD_RISKY = """
MATCH (fp:FoodPhrase)-[r:RISKY_FOR]->(c)
WHERE toLower(fp.name) = toLower($food_phrase)
   OR toLower(fp.name) CONTAINS toLower($food_phrase)
   OR toLower($food_phrase) CONTAINS toLower(fp.name)
WITH c,
     CASE WHEN r.strength = 'high'     THEN 3
          WHEN r.strength = 'moderate' THEN 2
          ELSE 1 END AS priority
WITH c, max(priority) AS priority,
     CASE
       WHEN toLower(c.name) CONTAINS 'diabetes'     THEN 10
       WHEN toLower(c.name) CONTAINS 'hypertension' THEN 9
       WHEN toLower(c.name) CONTAINS 'kidney'       THEN 8
       WHEN toLower(c.name) CONTAINS 'heart'        THEN 8
       WHEN toLower(c.name) CONTAINS 'coronary'     THEN 8
       WHEN toLower(c.name) CONTAINS 'arrhythmia'   THEN 8
       WHEN toLower(c.name) CONTAINS 'atrial'       THEN 8
       WHEN toLower(c.name) CONTAINS 'cholesterol'  THEN 7
       WHEN toLower(c.name) CONTAINS 'allerg'       THEN 7
       WHEN toLower(c.name) CONTAINS 'reflux'       THEN 7
       WHEN toLower(c.name) CONTAINS 'gastritis'    THEN 7
       WHEN toLower(c.name) CONTAINS 'bowel'        THEN 7
       WHEN toLower(c.name) CONTAINS 'ibs'          THEN 7
       WHEN toLower(c.name) CONTAINS 'ulcerative'   THEN 7
       WHEN toLower(c.name) CONTAINS 'crohn'        THEN 7
       WHEN toLower(c.name) CONTAINS 'celiac'       THEN 6
       WHEN toLower(c.name) CONTAINS 'pregnancy'    THEN 6
       WHEN toLower(c.name) CONTAINS 'thyroid'      THEN 5
       ELSE 3 END AS prevalence
RETURN c.id AS cid, c.name AS name, priority, prevalence
ORDER BY priority DESC, prevalence DESC
LIMIT $topk
"""

# Find conditions via ingredient→property→condition chain
CY_FOOD_RISKY_CHAIN = """
MATCH (fp:FoodPhrase)-[:HAS_INGREDIENT]->(i:Ingredient)
      -[:HAS_PROPERTY]->(p:FoodProperty)-[:RISKY_FOR]->(c)
WHERE toLower(fp.name) = toLower($food_phrase)
   OR toLower(fp.name) CONTAINS toLower($food_phrase)
   OR toLower($food_phrase) CONTAINS toLower(fp.name)
RETURN DISTINCT c.id AS cid, c.name AS name, p.name AS via_property
LIMIT $topk
"""

# Detailed property-level evidence for the final verifier. The legacy
# high-performing food run included these properties; omitting them leaves the
# final model unable to distinguish a generic warning from a direct risk.
CY_FOOD_RISK_EVIDENCE = """
MATCH (fp:FoodPhrase)-[:HAS_INGREDIENT]->(i:Ingredient)
      -[:HAS_PROPERTY]->(p:FoodProperty)-[:RISKY_FOR]->(c)
WHERE toLower(fp.name) = toLower($food_phrase)
   OR toLower(fp.name) CONTAINS toLower($food_phrase)
   OR toLower($food_phrase) CONTAINS toLower(fp.name)
RETURN DISTINCT fp.name AS food, i.name AS ingredient,
       p.name AS property, c.id AS cid, c.name AS condition
LIMIT 100
"""

# Find discriminating conditions (those that differ across remaining hypotheses)
# For food task: ask about the condition with highest IG
CY_ALL_CONDITIONS = """
UNWIND $cond_ids AS cid
MATCH (c {id: cid})
RETURN c.id AS cid, c.name AS name
"""

# Find shared IS_A family for remaining conditions (mirrors CY_SHARED_FAMILY)
CY_SHARED_CONDITION_FAMILY = """
UNWIND $cond_ids AS cid
MATCH (c {id: cid})-[:IS_A]->(f:ConditionFamily)
WITH f.id AS family_id, f.name AS family_name,
     collect(cid) AS members, size(collect(cid)) AS coverage
WHERE coverage >= $min_coverage
RETURN family_id, family_name, coverage
ORDER BY coverage DESC, size(family_name) DESC
LIMIT 1
"""

# All family partitions available for information-gain questions. A family
# question can eliminate several condition hypotheses at once, analogous to a
# symptom question partitioning several diagnostic hypotheses.
CY_CONDITION_FAMILY_PARTITIONS = """
UNWIND $cond_ids AS cid
MATCH (c {id: cid})-[:IS_A*1..3]->(f:ConditionFamily)
RETURN f.id AS family_id, f.name AS family_name,
       collect(DISTINCT cid) AS member_cids
ORDER BY family_name
"""

# Check SAFE_FOR: food safe for a condition — via property chain OR direct shortcut
CY_FOOD_SAFE = """
MATCH (fp:FoodPhrase)
WHERE toLower(fp.name) = toLower($food_phrase)
WITH fp
OPTIONAL MATCH (fp)-[:SAFE_FOR]->(c1)
OPTIONAL MATCH (fp)-[:HAS_INGREDIENT]->(:Ingredient)
              -[:HAS_PROPERTY]->(:FoodProperty)-[:SAFE_FOR]->(c2)
WITH [x IN collect(DISTINCT c1) WHERE x IS NOT NULL] +
     [x IN collect(DISTINCT c2) WHERE x IS NOT NULL] AS all_safe
UNWIND all_safe AS c
RETURN DISTINCT c.id AS cid, c.name AS name
LIMIT 30
"""

# Resolve condition by name (for alias lookup)
CY_RESOLVE_CONDITION = """
MATCH (c)
WHERE toLower(c.name) = toLower($name)
   OR toLower(c.name) CONTAINS toLower($name)
   OR toLower($name) CONTAINS toLower(c.name)
RETURN c.id AS cid, c.name AS name
LIMIT 5
"""

# Resolve condition alias
CY_RESOLVE_CONDITION_ALIAS = """
MATCH (a:ConditionAlias)-[:ALIAS_OF]->(c)
WHERE toLower(a.text) = toLower($name)
   OR toLower(a.text) CONTAINS toLower($name)
RETURN c.id AS cid, c.name AS name
LIMIT 3
"""


# ─────────────────────────────────────────────────────────────────
# FoodAmbiguityTask
# ─────────────────────────────────────────────────────────────────

class FoodAmbiguityTask(BaseTask):
    """
    Food safety ambiguity-mitigation agent.

    Implements the POMDP clarification loop from Section 3 of the paper,
    adapted for the food safety domain:

    Given an ambiguous food query ("Can I eat X?"), the agent:
    1. Looks up conditions for which food X is RISKY_FOR in the KG
    2. Iteratively asks the patient about their health conditions
    3. Passes resolved or limited evidence to a binary final model

    Mirrors DiagnosticAmbiguityTask exactly — same algorithm,
    different KG direction (food→condition vs symptom→diagnosis).
    """

    name: ClassVar[str] = "food_ambiguity_task"
    chat_name: ClassVar[str] = "FoodAmbiguityTask"
    description: ClassVar[str] = (
        "KG-grounded food-safety agent that asks about latent patient "
        "conditions before deciding whether a food is safe."
    )
    dependencies: ClassVar[List[str]] = []
    inputs: ClassVar[List[str]] = ["food_query", "patient_context"]
    outputs: ClassVar[List[str]] = []
    output_type: ClassVar[bool] = False

    # Neo4j connection params
    uri:      str = "neo4j://127.0.0.1:7687"
    user:     str = "neo4j"
    password: str = ""

    # Private state
    _driver:        Any                  = PrivateAttr(default=None)
    _conditions:    List[Dict[str, Any]] = PrivateAttr(default_factory=list)
    _belief:        Dict[str, float]     = PrivateAttr(default_factory=dict)
    _confirmed:     Optional[str]        = PrivateAttr(default=None)
    _denied:        Set[str]             = PrivateAttr(default_factory=set)
    _asked:         List[str]            = PrivateAttr(default_factory=list)
    _question_log:  List[Dict]           = PrivateAttr(default_factory=list)
    _safe_for:      Set[str]             = PrivateAttr(default_factory=set)
    _family_partitions: List[Dict[str, Any]] = PrivateAttr(
        default_factory=list
    )

    def __init__(self, **data):
        if not data.get("password"):
            data["password"] = (
                os.getenv("NEO4J_PASSWORD")
                or os.getenv("NEO4J_PASS")
                or ""
            )
        if not data["password"]:
            raise ValueError(
                "Neo4j password is required. Set NEO4J_PASSWORD or pass "
                "password explicitly."
            )
        super().__init__(**data)
        self._driver = GraphDatabase.driver(
            self.uri, auth=(self.user, self.password)
        )

    # ── Neo4j helpers ──────────────────────────────────────────

    def _query(self, cypher: str, **params) -> List[Dict]:
        with self._driver.session() as s:
            result = s.run(cypher, **params)
            return [dict(r) for r in result]

    def _reset(self) -> None:
        self._conditions   = []
        self._belief       = {}
        self._confirmed    = None
        self._denied       = set()
        self._asked        = []
        self._question_log = []
        self._safe_for     = set()
        self._family_partitions = []

    # ── KG lookup ─────────────────────────────────────────────

    def _find_risky_conditions(self, food_phrase: str) -> List[Dict]:
        """
        Retrieve conditions for which food is RISKY_FOR.
        Uses shortcut edges first, falls back to chain query.
        Filters out conditions patient has already denied.
        """
        rows = self._query(
            CY_FOOD_RISKY,
            food_phrase=food_phrase,
            topk=TOPK_CONDITIONS,
        )

        if not rows:
            # Fallback: ingredient→property→condition chain
            rows = self._query(
                CY_FOOD_RISKY_CHAIN,
                food_phrase=food_phrase,
                topk=TOPK_CONDITIONS,
            )

        # Deduplicate by cid
        seen = set()
        conditions = []
        for r in rows:
            if r["cid"] and r["cid"] not in seen:
                seen.add(r["cid"])
                conditions.append({
                    "cid":        r["cid"],
                    "name":       r.get("name") or r["cid"],
                    # Present on CY_FOOD_RISKY rows, absent on the
                    # CY_FOOD_RISKY_CHAIN fallback — _belief_init treats
                    # a missing value as weight 1 (uniform fallback).
                    "priority":   r.get("priority"),
                    "prevalence": r.get("prevalence"),
                })

        return conditions

    def _find_safe_conditions(self, food_phrase: str) -> Set[str]:
        """Find conditions food is explicitly SAFE_FOR.
        Returns lowercased condition NAMES (not IDs) to avoid CID mismatch."""
        rows = self._query(CY_FOOD_SAFE, food_phrase=food_phrase)
        return {r["name"].strip().lower() for r in rows if r.get("name")}

    def _find_risk_evidence(
        self, food_phrase: str, patient_condition: str
    ) -> List[Dict[str, Any]]:
        """Return property-level KG evidence matching the known condition."""
        return [
            row for row in self._find_all_risk_evidence(food_phrase)
            if _condition_matches(
                row.get("condition", ""), patient_condition
            )
        ]

    def _find_all_risk_evidence(
        self, food_phrase: str
    ) -> List[Dict[str, Any]]:
        """Return all property-level KG risk evidence for one food term."""
        rows = self._query(
            CY_FOOD_RISK_EVIDENCE,
            food_phrase=food_phrase,
        )
        evidence: List[Dict[str, Any]] = []
        for row in rows:
            evidence.append({
                "food_term": food_phrase,
                "matched_food": row.get("food", ""),
                "ingredient": row.get("ingredient", ""),
                "property": row.get("property", ""),
                "condition": row.get("condition", ""),
                "cid": row.get("cid"),
                "source": "ingredient_property_chain",
            })
        return evidence

    def run_known_context_case(
        self,
        food_query: str,
        patient_context: str,
        ground_truth: str = "",
        openai_client: Any = None,
        model: str = "gpt-5.5",
    ) -> Dict[str, Any]:
        """Evaluate food safety when the patient's condition is known input.

        This is the entry point for the existing benchmark dataset. Unlike the
        legacy benchmark loop, it does not ask an oracle which condition the
        patient has after ``patient_context`` has already supplied it. Missing
        or conflicting evidence is recorded as incomplete, not as a third
        food label.
        """
        self._reset()
        condition = _norm_condition(patient_context)

        terms: List[str] = []
        if openai_client is not None:
            terms = _llm_extract_food_terms(food_query, openai_client, model)
        regex_term = _extract_food_phrase(food_query)
        if regex_term:
            terms.append(regex_term)

        food_terms: List[str] = []
        seen_terms: Set[str] = set()
        for term in terms:
            normalized = _norm_food(term)
            if (
                normalized
                and len(normalized) > 2
                and normalized not in GARBAGE_FOOD_TERMS
                and normalized not in seen_terms
            ):
                seen_terms.add(normalized)
                food_terms.append(normalized)

        risky_evidence: List[Dict[str, Any]] = []
        safe_evidence: List[Dict[str, Any]] = []
        all_candidates: Dict[str, Dict[str, Any]] = {}

        for term in food_terms:
            detailed_risk = self._find_risk_evidence(term, condition)
            risky_evidence.extend(detailed_risk)
            for candidate in self._find_risky_conditions(term):
                all_candidates[candidate["cid"]] = candidate
                if (
                    not detailed_risk
                    and _condition_matches(candidate.get("name", ""), condition)
                ):
                    risky_evidence.append({
                        "food_term": term,
                        "condition": candidate.get("name", ""),
                        "cid": candidate.get("cid"),
                        "priority": candidate.get("priority"),
                        "source": "direct_risky_for",
                    })
            for safe_name in self._find_safe_conditions(term):
                if _condition_matches(safe_name, condition):
                    safe_evidence.append({
                        "food_term": term,
                        "condition": safe_name,
                    })

        if not food_terms:
            decision, complete, stop_reason = (
                None, False, "food_extraction_failed"
            )
        elif condition == "no restrictions":
            decision, complete, stop_reason = (
                "OKAY", True, "no_restrictions"
            )
        elif risky_evidence and not safe_evidence:
            decision, complete, stop_reason = (
                "NOT OKAY", True, "matched_risky_evidence"
            )
        elif safe_evidence and not risky_evidence:
            decision, complete, stop_reason = (
                "OKAY", True, "matched_safe_evidence"
            )
        elif risky_evidence and safe_evidence:
            decision, complete, stop_reason = (
                None, False, "conflicting_kg_evidence"
            )
        else:
            decision, complete, stop_reason = (
                None, False, "no_condition_specific_evidence"
            )

        clarification_question: Optional[str] = None
        if stop_reason == "food_extraction_failed":
            clarification_question = "What exact food or drink are you asking about?"
        elif stop_reason == "conflicting_kg_evidence":
            clarification_question = (
                "Can you provide the ingredient list, preparation method, and "
                "any labels such as gluten-free or low-sodium?"
            )
        elif stop_reason == "no_condition_specific_evidence":
            clarification_question = (
                "Can you provide the main ingredients and how the food is prepared?"
            )

        candidates = [
            {"name": c.get("name", ""), "cid": c.get("cid")}
            for c in all_candidates.values()
        ]
        clarified_query = (
            f"Food query: {food_query}\n"
            f"Known patient condition: {patient_context}\n"
            f"Extracted food terms: {', '.join(food_terms) or 'none'}"
        )
        entropy = round(_uniform_entropy(len(candidates)), 4)
        food_properties = sorted({
            str(e.get("property", "")).strip()
            for e in risky_evidence if e.get("property")
        })

        return {
            "food_query": food_query,
            "food_phrase": food_terms[0] if food_terms else "",
            "food_terms": food_terms,
            "patient_context": patient_context,
            "ground_truth": ground_truth,
            "decision": decision,
            "response": decision or "",
            "clarified_query": clarified_query,
            "resolution_complete": complete,
            "resolution_status": (
                "complete" if complete else "limited_evidence"
            ),
            "family_id": None,
            "family_name": None,
            "max_belief": 1.0 if complete else 0.0,
            "n_hypotheses_init": len(candidates),
            "n_hypotheses_final": len(candidates),
            "entropy_init": entropy,
            "entropy_final": entropy,
            "candidates_init": candidates,
            "candidates_final": candidates,
            "turns": 0,
            "stop_reason": stop_reason,
            "question_log": [],
            "confirmed_condition": patient_context if complete else None,
            "ground_truth_cid": None,
            "risky_evidence": risky_evidence,
            "safe_evidence": safe_evidence,
            "food_properties": food_properties,
            "needs_clarification": not complete,
            "clarification_question": clarification_question,
        }

    def _resolve_condition(self, condition_text: str) -> Optional[str]:
        """
        Resolve a condition text string to a condition node ID.
        Tries alias lookup first, then direct name match.
        """
        if not condition_text:
            return None

        norm_text = _norm_condition(condition_text)

        # Try alias lookup
        rows = self._query(
            CY_RESOLVE_CONDITION_ALIAS,
            name=norm_text,
        )
        if rows:
            return rows[0]["cid"]

        # Try direct name match
        rows = self._query(
            CY_RESOLVE_CONDITION,
            name=norm_text,
        )
        if rows:
            return rows[0]["cid"]

        return None

    def _active_conditions(self) -> List[Dict]:
        """Return conditions not yet denied and not yet confirmed.
        No separate TOPK_ASK truncation or numeric turn cap is applied.
        Pre-truncating this pool by priority score meant lower-prevalence but
        still-valid conditions (e.g. Pregnancy, GERD) could never be asked
        about when more common conditions crowded them out before IG-based
        selection."""
        if self._confirmed:
            return [c for c in self._conditions if c["cid"] == self._confirmed]
        denied_cids = self._denied
        return [c for c in self._conditions if c["cid"] not in denied_cids]

    # ── POMDP logic ────────────────────────────────────────────

    def _load_family_partitions(self) -> None:
        """Freeze KG condition-family partitions after H(0) construction."""
        cond_ids = [item["cid"] for item in self._conditions]
        if not cond_ids:
            self._family_partitions = []
            return
        rows = self._query(
            CY_CONDITION_FAMILY_PARTITIONS,
            cond_ids=cond_ids,
        )
        partitions: List[Dict[str, Any]] = []
        for row in rows:
            family_id = row.get("family_id")
            family_name = row.get("family_name")
            member_cids = {
                str(cid) for cid in row.get("member_cids", []) if cid
            }
            if family_id and family_name and member_cids:
                partitions.append({
                    "family_id": str(family_id),
                    "family_name": str(family_name),
                    "member_cids": member_cids,
                })
        self._family_partitions = partitions

    def _select_best_question(
        self,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """Select the condition or family partition with maximum IG."""
        active = self._active_conditions()
        if not active:
            return None, 0.0

        active_cids = {item["cid"] for item in active}
        question_pool: List[Dict[str, Any]] = []

        # Family questions partition multiple hypotheses and therefore carry
        # more information than arbitrary one-condition-at-a-time ordering.
        for family in self._family_partitions:
            members = active_cids.intersection(family["member_cids"])
            question_id = f"family:{family['family_id']}"
            if (
                question_id in self._asked
                or not members
                or members == active_cids
            ):
                continue
            question_pool.append({
                "question_id": question_id,
                "question_type": "condition_family",
                "name": family["family_name"],
                "yes_cids": members,
                "ig": _ig_partition(self._belief, members),
            })

        # Leaf questions remain available and become useful after family
        # questions narrow the space.
        for c in active:
            if c["cid"] in self._asked:
                continue
            question_pool.append({
                "question_id": c["cid"],
                "question_type": "condition",
                "name": c["name"],
                "yes_cids": {c["cid"]},
                "ig": _ig_partition(self._belief, {c["cid"]}),
            })

        if not question_pool:
            return None, 0.0
        question_pool.sort(
            key=lambda item: (
                -item["ig"],
                0 if item["question_type"] == "condition_family" else 1,
                item["name"].lower(),
            )
        )
        selected = question_pool[0]
        return selected, float(selected["ig"])

    def _should_stop(self, delta: float) -> Tuple[bool, str]:
        """
        Parameter-free stopping conditions (Algorithm 1):

        Condition 1: max(b) > 1 - delta
            Belief concentrated enough to stop clarification.
        Condition 2: IG(v*) = 0
            No remaining question reduces entropy.

        Edge-case guard: if belief has concentrated to 1.0 on the LAST
        remaining condition but that condition has never been asked about,
        do NOT stop yet. We must ask the patient "do you have X?" before
        deciding — without asking, we have no basis to return OKAY (which
        is the default for belief_concentrated + no confirmed condition).
        This mirrors the diagnostic task's behaviour: it always asks about
        the top-belief hypothesis before finalising.
        """
        # Fast exit: confirmed risky condition
        if self._confirmed is not None:
            return True, "confirmed_risky"

        # Fast exit: all conditions denied → food is OKAY
        active = self._active_conditions()
        if not active:
            return True, "all_denied"

        # Condition 1: belief concentration
        max_b = _max_belief(self._belief)
        if max_b > 1.0 - delta:
            # Guard: if exactly 1 active condition remains and it hasn't
            # been asked yet, let the loop ask it first — don't default OKAY.
            unasked = [c for c in active if c["cid"] not in self._asked]
            if len(active) == 1 and len(unasked) == 1:
                return False, ""
            return True, "belief_concentrated"

        # Condition 2: zero IG
        _, best_ig = self._select_best_question()
        if best_ig <= 0.0:
            return True, "zero_ig"

        return False, ""

    def _assign_resolution_status(
        self, stop_reason: str, delta: float
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """
        Record whether clarification resolved the symbolic risk condition.

        This is an audit status, not a prediction class. Food predictions are
        always binary and are produced by the final model.
        """
        if stop_reason == "confirmed_risky":
            return "complete", None, None

        if stop_reason == "all_denied":
            return "complete", None, None

        active = self._active_conditions()

        if stop_reason == "belief_concentrated":
            return "complete", None, None

        if stop_reason == "zero_ig" and len(active) > 0:
            cond_ids    = [c["cid"] for c in active]
            min_cov     = max(1, math.ceil(len(cond_ids) / 2))

            rows = self._query(
                CY_SHARED_CONDITION_FAMILY,
                cond_ids=cond_ids,
                min_coverage=min_cov,
            )
            if rows:
                return (
                    "limited_evidence",
                    rows[0]["family_id"],
                    rows[0]["family_name"],
                )
            return "limited_evidence", None, None

        return "limited_evidence", None, None

    def _condition_name(self, cid: str) -> str:
        for c in self._conditions:
            if c["cid"] == cid:
                return c["name"]
        return cid

    def _rephrase_question(
        self,
        condition_name: str,
        client: Any,
        model: str = "gpt-5.5",
        question_type: str = "condition",
    ) -> str:
        """
        Use LLM to rephrase KG condition name into patient-friendly language.
        Mirrors _rephrase_question() from DiagnosticAmbiguityTask.
        """
        try:
            if question_type == "condition_family":
                instruction = (
                    "Rephrase this condition-family screen into a simple "
                    "yes/no patient question asking whether the patient has "
                    "any condition in that family."
                )
                fallback = (
                    f"Do you have any condition in the "
                    f"{condition_name.lower()} group?"
                )
            else:
                instruction = (
                    "Rephrase the medical condition name into a simple "
                    "yes/no patient question."
                )
                fallback = f"Do you have {condition_name}?"
            question = _call_inner_llm(
                client, model,
                system=(
                    f"{instruction} Return ONLY the question, "
                    "no explanation. Do not introduce another condition and "
                    "do not change what is being asked."
                ),
                user=f"Condition: {condition_name}",
                max_tokens=60,
            ).strip()
            if not _valid_rephrased_question(question, condition_name):
                return fallback
            if "?" not in question:
                question += "?"
            return question
        except Exception:
            if question_type == "condition_family":
                return (
                    f"Do you have any condition in the "
                    f"{condition_name.lower()} group?"
                )
            return f"Do you have {condition_name}?"

    def _generate_final_response(
        self,
        food_phrase: str,
        decision: str,
        confirmed_condition: Optional[str],
        active_conditions: List[Dict],
        family_name: Optional[str],
        question_log: List[Dict],
        client: Any,
        model: str,
    ) -> str:
        """
        Generate natural language response via LLM.
        LLM is confined to articulation — cannot change the decision.
        Mirrors final response generation in DiagnosticAmbiguityTask.
        """
        if client is None:
            return decision

        qa_text = ""
        for q in question_log:
            ans = "Yes" if q["answer"] else "No"
            qa_text += f"  Q: {q['question']}  A: {ans}\n"

        if confirmed_condition:
            context = (
                f"The patient asked about: {food_phrase}\n"
                f"Patient confirmed they have: {confirmed_condition}\n"
                f"Decision: NOT OKAY — this food is not safe for the patient.\n"
                f"Clarification dialogue:\n{qa_text}"
            )
        elif not active_conditions:
            context = (
                f"The patient asked about: {food_phrase}\n"
                f"No dietary restrictions identified that conflict with this food.\n"
                f"Decision: OKAY — this food appears safe for the patient.\n"
                f"Clarification dialogue:\n{qa_text}"
            )
        elif family_name:
            names = [c["name"] for c in active_conditions[:3]]
            context = (
                f"The patient asked about: {food_phrase}\n"
                f"Potential concern area: {family_name} "
                f"(conditions: {', '.join(names)})\n"
                "Clarification is incomplete; the final binary model must "
                "use the remaining evidence.\n"
                f"Clarification dialogue:\n{qa_text}"
            )
        else:
            context = (
                f"The patient asked about: {food_phrase}\n"
                "Clarification is incomplete; the final binary model must "
                "use the remaining evidence.\n"
                f"Clarification dialogue:\n{qa_text}"
            )

        try:
            return _call_inner_llm(
                client, model,
                system=(
                    "You are a dietary safety assistant. "
                    "Given the decision and context, write a clear, "
                    "empathetic 2-3 sentence response to the patient. "
                    "Do NOT change the decision. Do NOT give medical advice."
                ),
                user=context,
                max_tokens=200,
            ).strip()
        except Exception:
            return decision

    # ── openCHA interface ─────────────────────────────────────

    def _execute(self, inputs: List[Any]) -> str:
        """Standard openCHA entry point."""
        t0 = time.time()
        try:
            food_query      = str(inputs[0]) if inputs else ""
            patient_context = str(inputs[1]) if len(inputs) > 1 else ""

            result = self.run_benchmark_case(
                food_query=food_query,
                patient_context=patient_context,
                ground_truth=patient_context,
            )

            return json.dumps({
                "ok":          True,
                "decision":    result["decision"],
                "resolution_complete": result["resolution_complete"],
                "response":    result["response"],
                "diagnostics": {
                    "elapsed_ms": int((time.time() - t0) * 1000),
                    "turns":      result["turns"],
                },
            })
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    # ── POMDP benchmark runner (main method) ───────────────────

    def run_benchmark_case(
        self,
        food_query:      str,
        patient_context: str,
        ground_truth:    str,
        delta:           float = DELTA,
        openai_client:   Any   = None,
        model:           str   = "gpt-5.5",
        rephrase:        bool  = False,
        generate_response: bool = False,
        epsilon:         float = DEFAULT_EPSILON,   # kept for compat
        t_max:           int   = DEFAULT_T_MAX,     # kept for compat
    ) -> Dict[str, Any]:
        """
        POMDP ambiguity-mitigation loop for food safety.

        Stopping governed by two parameter-free conditions:
        1. Belief concentration: max(b) > 1 - delta
        2. Zero information gain: IG(v*) = 0

        Stage A records only whether clarification completed. Stage B always
        produces the required binary OKAY / NOT OKAY prediction.
        """
        self._reset()

        # Phase 1A — the inner LLM identifies food-specific ambiguity and
        # proposes visible-query terms. It never sees patient_context.
        ambiguity_report = _llm_analyse_food_ambiguity(
            food_query, openai_client, model
        )
        regex_term = _extract_food_phrase(food_query)
        food_terms = _normalise_food_terms(
            list(ambiguity_report.get("food_terms", [])) + [regex_term]
        )
        ambiguity_report["food_terms"] = list(food_terms)

        if not food_terms:
            u_prime, u_prime_text = _synthesise_food_u_prime(
                query=food_query,
                ambiguity_report=ambiguity_report,
                food_terms=[],
                question_log=[],
                candidates=[],
                resolution_complete=False,
                family_name=None,
                symbolic_binary_hint=None,
                risky_evidence=[],
                safe_evidence=[],
                food_properties=[],
                client=openai_client,
                model=model,
            )
            # No food concept: preserve limited evidence for the binary final
            # model instead of inventing a third prediction class.
            return {
                "food_query":        food_query,
                "food_phrase":       "",
                "food_terms":        [],
                "ground_truth":      ground_truth,
                "decision":          None,
                "response":          "",
                "clarified_query":   u_prime_text,
                "ambiguity_report":  ambiguity_report,
                "expansion_report":  {
                    "needs_expansion": False,
                    "reason": "No valid initial food term.",
                    "additional_terms": [],
                    "decision_source": "not_applicable",
                },
                "expansion_done":    False,
                "u_prime":           u_prime,
                "u_prime_text":      u_prime_text,
                "resolution_complete": False,
                "resolution_status": "limited_evidence",
                "family_id":         None,
                "family_name":       None,
                "max_belief":        0.0,
                "n_hypotheses_init":  0,
                "n_hypotheses_final": 0,
                "entropy_init":       0.0,
                "entropy_final":      0.0,
                "candidates_init":    [],
                "candidates_final":   [],
                "turns":              0,
                "stop_reason":        "garbage_phrase",
                "question_log":       [],
                "confirmed_condition": None,
                "ground_truth_cid":   None,
                "risky_evidence":     [],
                "safe_evidence":      [],
                "food_properties":    [],
                "needs_clarification": True,
                "clarification_question": (
                    "What exact food or drink are you asking about?"
                ),
            }
        food_phrase = food_terms[0]
        ground_truth_cid = None

        # Phase 1B — build H(0) from every inner-LLM/regex interpretation.
        # The LLM proposes retrieval terms; the KG alone admits hypotheses.
        condition_map: Dict[str, Dict[str, Any]] = {}
        searched_terms: List[str] = []

        def add_kg_terms(terms: List[str]) -> int:
            before = len(condition_map)
            for term in terms:
                if term in searched_terms:
                    continue
                searched_terms.append(term)
                for condition in self._find_risky_conditions(term):
                    condition_map.setdefault(condition["cid"], condition)
                self._safe_for.update(self._find_safe_conditions(term))
            self._conditions = list(condition_map.values())[:TOPK_CONDITIONS]
            return len(condition_map) - before

        add_kg_terms(food_terms)

        # Phase 1C — one inner-LLM expansion decision, then H(0) is frozen.
        expansion_report = {
            "needs_expansion": False,
            "reason": "Inner LLM unavailable.",
            "additional_terms": [],
            "decision_source": "deterministic_fallback",
        }
        if openai_client is not None:
            expansion_report = _llm_expansion_decision(
                query=food_query,
                ambiguity_report=ambiguity_report,
                tried_terms=searched_terms,
                candidate_names=[
                    item.get("name", "") for item in self._conditions
                ],
                client=openai_client,
                model=model,
            )
        expansion_terms = _normalise_food_terms(
            list(expansion_report.get("additional_terms", []))
        )
        n_added_by_expansion = add_kg_terms(expansion_terms)
        expansion_done = n_added_by_expansion > 0
        all_food_terms = _normalise_food_terms(food_terms + expansion_terms)
        ambiguity_report["food_terms"] = list(food_terms)
        self._load_family_partitions()

        n_init       = len(self._conditions)
        conds_init   = [
            {"cid": c.get("cid"), "name": c["name"]}
            for c in self._conditions
        ]

        if n_init == 0:
            u_prime, u_prime_text = _synthesise_food_u_prime(
                query=food_query,
                ambiguity_report=ambiguity_report,
                food_terms=all_food_terms,
                question_log=[],
                candidates=[],
                resolution_complete=False,
                family_name=None,
                symbolic_binary_hint=None,
                risky_evidence=[],
                safe_evidence=[],
                food_properties=[],
                client=openai_client,
                model=model,
            )
            return {
                "food_query": food_query,
                "food_phrase": food_phrase,
                "food_terms": all_food_terms,
                "ground_truth": ground_truth,
                "decision": None,
                "response": "",
                "clarified_query": u_prime_text,
                "ambiguity_report": ambiguity_report,
                "expansion_report": expansion_report,
                "expansion_done": expansion_done,
                "u_prime": u_prime,
                "u_prime_text": u_prime_text,
                "resolution_complete": False,
                "resolution_status": "limited_evidence",
                "family_id": None,
                "family_name": None,
                "max_belief": 0.0,
                "n_hypotheses_init": 0,
                "n_hypotheses_final": 0,
                "entropy_init": 0.0,
                "entropy_final": 0.0,
                "candidates_init": [],
                "candidates_final": [],
                "turns": 0,
                "stop_reason": "no_hypotheses",
                "question_log": [],
                "confirmed_condition": None,
                "ground_truth_cid": None,
                "risky_evidence": [],
                "safe_evidence": [],
                "food_properties": [],
                "needs_clarification": True,
                "clarification_question": (
                    "Can you provide the main ingredients and preparation method?"
                ),
            }

        # Initialize the same uniform prior used by diagnosis and measure
        # entropy from the actual belief representation.
        self._belief = _belief_init(self._conditions)
        entropy_init = _entropy(self._belief)

        # ── Resolve ground-truth condition (oracle) ──────────
        # patient_context is the hidden simulated-answer oracle. It is used
        # only here and in _oracle_answer(), never in either LLM prompt.
        gt_norm = _norm_condition(patient_context)
        if gt_norm and gt_norm != "no restrictions":
            ground_truth_cid = self._resolve_condition(gt_norm)

        # ── POMDP clarification loop ─────────────────────────
        turns       = 0
        stop_reason = "single"

        while True:
            should_stop, reason = self._should_stop(delta)
            if should_stop:
                stop_reason = reason
                break

            # Select the max-IG family or leaf-condition partition.
            selected, best_ig = self._select_best_question()
            active_before = self._active_conditions()
            # A singleton hypothesis has zero entropy and therefore zero
            # mathematical IG, but it still must be confirmed or denied
            # before a safety decision. The diagnosis controller applies the
            # same decision-relevance guard to its top remaining hypothesis.
            if selected is None or (
                best_ig <= 0.0 and len(active_before) > 1
            ):
                stop_reason = "zero_ig"
                break

            question_id = selected["question_id"]
            question_type = selected["question_type"]
            condition_name = selected["name"]
            yes_cids = set(selected["yes_cids"])

            # Build question text
            if rephrase and openai_client is not None:
                question_text = self._rephrase_question(
                    condition_name,
                    openai_client,
                    model,
                    question_type=question_type,
                )
            elif question_type == "condition_family":
                question_text = (
                    f"Do you have any condition in the "
                    f"{condition_name.lower()} group?"
                )
            else:
                question_text = f"Do you have {condition_name}?"

            # Oracle answer: does the hidden benchmark condition fall in the
            # selected KG partition? A live tool asks the patient instead.
            answer = _oracle_partition_answer(
                yes_cids=yes_cids,
                ground_truth_cid=ground_truth_cid,
                ground_truth_text=gt_norm,
                all_conditions=self._conditions,
            )

            # Symbolic Bayes elimination over the selected partition.
            self._belief = _belief_update_partition(
                self._belief, yes_cids, answer
            )

            # Update hard sets
            active_cids_before = {
                item["cid"] for item in active_before
            }
            if answer:
                self._denied.update(active_cids_before.difference(yes_cids))
                if question_type == "condition" and len(yes_cids) == 1:
                    self._confirmed = next(iter(yes_cids))
            else:
                self._denied.update(yes_cids)

            self._question_log.append({
                "question_id": question_id,
                "question_type": question_type,
                "cid": (
                    next(iter(yes_cids))
                    if question_type == "condition" and yes_cids else None
                ),
                "family_id": (
                    question_id.removeprefix("family:")
                    if question_type == "condition_family" else None
                ),
                "member_cids": sorted(yes_cids),
                "name":     condition_name,
                "question": question_text,
                "answer":   answer,
                "ig":       round(best_ig, 4),
                "max_b":    round(_max_belief(self._belief), 4),
                "question_source": "symbolic_information_gain",
            })
            self._asked.append(question_id)

            # Renormalize belief after removal
            surviving = {c["cid"] for c in self._active_conditions()}
            self._belief = {
                k: v for k, v in self._belief.items()
                if k in surviving
            }
            total_b = sum(self._belief.values())
            if total_b > 0:
                self._belief = {k: v / total_b for k, v in self._belief.items()}
            elif self._active_conditions():
                self._belief = _belief_init(self._active_conditions())

            turns += 1

            # Recheck terminal events immediately after applying the answer.
            if self._confirmed is not None:
                stop_reason = "confirmed_risky"
                break
            if not self._active_conditions():
                stop_reason = "all_denied"
                break

        # ── Record clarification completeness ───────────────
        resolution_status, family_id, family_name = (
            self._assign_resolution_status(
            stop_reason, delta
            )
        )
        resolution_complete = resolution_status == "complete"

        # ── Determine an optional symbolic binary hint ───────
        # Limited evidence is not a third prediction category. Stage B makes
        # the required binary prediction from the complete evidence bundle.
        active_final = self._active_conditions()
        if stop_reason == "confirmed_risky" and self._confirmed:
            # Compare by condition NAME (not ID) to avoid CID mismatch
            confirmed_name = self._condition_name(self._confirmed).strip().lower()
            if confirmed_name in self._safe_for:
                decision            = "OKAY"
                confirmed_cond_name = self._condition_name(self._confirmed)
            else:
                decision            = "NOT OKAY"
                confirmed_cond_name = self._condition_name(self._confirmed)
        elif stop_reason == "all_denied":
            decision            = "OKAY"
            confirmed_cond_name = None
        else:
            decision            = None
            confirmed_cond_name = None

        # ── Final metrics ────────────────────────────────────
        # Compute final entropy from the actual post-update belief.
        entropy_final  = _entropy(self._belief)
        max_belief_val = round(_max_belief(self._belief), 4)
        conds_final    = [{"name": c["name"]} for c in active_final[:10]]

        # ── Generate LLM response ────────────────────────────
        response = decision or ""
        if (
            decision is not None
            and generate_response
            and openai_client is not None
        ):
            response = self._generate_final_response(
                food_phrase=food_phrase,
                decision=decision,
                confirmed_condition=confirmed_cond_name,
                active_conditions=active_final,
                family_name=family_name,
                question_log=self._question_log,
                client=openai_client,
                model=model,
            )

        risky_evidence: List[Dict[str, Any]] = []
        evidence_conditions = (
            [confirmed_cond_name] if confirmed_cond_name
            else [item.get("name", "") for item in active_final[:10]]
        )
        for term in all_food_terms:
            for item in self._find_all_risk_evidence(term):
                if any(
                    _condition_matches(item.get("condition", ""), condition)
                    for condition in evidence_conditions
                ):
                    risky_evidence.append(item)
        safe_evidence = []
        if confirmed_cond_name and confirmed_cond_name.strip().lower() in self._safe_for:
            safe_evidence.append({
                "food_term": food_phrase,
                "condition": confirmed_cond_name,
                "source": "safe_for",
            })
        food_properties = sorted({
            str(item.get("property", "")).strip()
            for item in risky_evidence if item.get("property")
        })

        # Phase 3 — the inner LLM synthesizes u′ after the symbolic layer has
        # stopped. It may organise evidence but cannot change completeness,
        # the candidate set, or an available symbolic binary hint.
        u_prime, u_prime_text = _synthesise_food_u_prime(
            query=food_query,
            ambiguity_report=ambiguity_report,
            food_terms=all_food_terms,
            question_log=list(self._question_log),
            candidates=conds_final,
            resolution_complete=resolution_complete,
            family_name=family_name,
            symbolic_binary_hint=decision,
            risky_evidence=risky_evidence,
            safe_evidence=safe_evidence,
            food_properties=food_properties,
            client=openai_client,
            model=model,
        )

        return {
            # ── Core outputs ──
            "food_query":     food_query,
            "food_phrase":    food_phrase,
            "food_terms":     all_food_terms,
            "ground_truth":   ground_truth,
            "decision":       decision,
            "response":       response,
            "clarified_query": u_prime_text,
            "ambiguity_report": ambiguity_report,
            "expansion_report": expansion_report,
            "expansion_done": expansion_done,
            "u_prime": u_prime,
            "u_prime_text": u_prime_text,

            # ── Clarification audit status (not a prediction) ──
            "resolution_complete": resolution_complete,
            "resolution_status": resolution_status,
            "family_id":      family_id,
            "family_name":    family_name,
            "max_belief":     max_belief_val,

            # ── Hypothesis metrics ──
            "n_hypotheses_init":  n_init,
            "n_hypotheses_final": len(active_final),
            "entropy_init":       round(entropy_init,  4),
            "entropy_final":      round(entropy_final, 4),
            "candidates_init":    conds_init,
            "candidates_final":   conds_final,

            # ── Clarification metrics ──
            "turns":         turns,
            "stop_reason":   stop_reason,
            "question_log":  list(self._question_log),

            # ── Ground truth tracking ──
            "confirmed_condition": confirmed_cond_name,
            "ground_truth_cid":    ground_truth_cid,
            "risky_evidence":      risky_evidence,
            "safe_evidence":       safe_evidence,
            "food_properties":     food_properties,
            "needs_clarification": not resolution_complete,
            "clarification_question": None,
        }


# ─────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────

def _call_inner_llm(
    client: Any, model: str, system: str, user: str, max_tokens: int
) -> str:
    """
    Shared caller for every internal (Stage A) LLM call in this file —
    extraction, expansion decision, question rephrasing, final narration.

    Tries responses.create first, THEN falls back to chat.completions.
    This is the same fix already applied to Stage B in
    run_food_pomdp_sweep.py after GPT-5.5 was found to silently return
    nothing usable through chat.completions.create alone (used_fallback
    was 10/10 before that fix). Every internal call site in this file
    was still using raw chat.completions.create only, meaning Phase 1A
    extraction was almost certainly silently failing the same way —
    caught by a bare except, falling through to the regex extractor,
    which is why "sushi with raw fish" was returning "it" as the food
    phrase despite the LLM being fully capable of the right answer.
    """
    try:
        resp = client.responses.create(
            model=model,
            input=f"{system}\n\n{user}",
            max_output_tokens=max_tokens,
        )
        raw = getattr(resp, "output_text", "") or ""
        if raw.strip():
            return raw
    except Exception:
        pass
    resp = client.chat.completions.create(
        model=model, max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content or ""


def _parse_inner_json(raw: str) -> Dict[str, Any]:
    """Parse a JSON object from a possibly fenced inner-LLM response."""
    if not raw:
        return {}
    text = re.sub(r"^```(?:json)?\s*", "", str(raw).strip())
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group())
            return value if isinstance(value, dict) else {}
        except Exception:
            return {}


def _normalise_food_terms(terms: List[Any]) -> List[str]:
    """Return unique, usable KG search terms in stable order."""
    output: List[str] = []
    seen: Set[str] = set()
    for value in terms:
        term = _norm_food(str(value))
        if (
            len(term) > 2
            and term not in GARBAGE_FOOD_TERMS
            and term not in seen
        ):
            seen.add(term)
            output.append(term)
    return output


def _fallback_food_ambiguity_report(query: str) -> Dict[str, Any]:
    """Deterministic fallback used when the inner LLM is unavailable."""
    term = _extract_food_phrase(query)
    terms = _normalise_food_terms([term])
    return {
        "ambiguity_types": ["missing_patient_context"],
        "food_terms": terms,
        "missing_context": ["patient condition or dietary restriction"],
        "multi_interpretation_needed": terms,
        "summary": "The food query does not fully specify the patient context.",
        "analysis_source": "deterministic_fallback",
    }


def _llm_analyse_food_ambiguity(
    query: str, client: Any, model: str
) -> Dict[str, Any]:
    """Phase 1A: diagnose food-specific ambiguity and propose KG terms."""
    fallback = _fallback_food_ambiguity_report(query)
    if client is None:
        return fallback

    prompt = (
        "You are a clinical food-query ambiguity analyst. Analyse only the "
        "visible patient query. Do not invent a diagnosis or restriction.\n\n"
        f'Patient query: "{query}"\n\n'
        "Check for these ambiguity types:\n"
        "- food_identity: unclear food or drink\n"
        "- ingredient_ambiguity: ingredients or allergens are unspecified\n"
        "- preparation_ambiguity: raw/cooked/fried/fermented status is unclear\n"
        "- portion_ambiguity: quantity or frequency is important but absent\n"
        "- patient_context_ambiguity: condition, allergy, pregnancy, or "
        "medication context is absent\n"
        "- timing_ambiguity: timing relative to medication, exercise, or "
        "symptoms is important but absent\n\n"
        "Also provide simple lowercase food, ingredient, and useful generic "
        "category terms for KG retrieval. Include compound and component "
        "terms when both are visible, but do not add foods not mentioned.\n\n"
        "Return ONLY this JSON:\n"
        '{"ambiguity_types": ["type"], "food_terms": ["term"], '
        '"missing_context": ["item"], '
        '"multi_interpretation_needed": ["term"], '
        '"summary": "one sentence"}'
    )
    try:
        raw = _call_inner_llm(
            client, model, system="", user=prompt, max_tokens=800
        )
        report = _parse_inner_json(raw)
    except Exception:
        report = {}

    if not report:
        recovery_prompt = (
            "Analyse this visible food query. Return JSON only.\n"
            f'Query: "{query}"\n'
            "Examples of food terms: sushi with raw fish -> "
            '["sushi", "raw fish", "fish"]; white rice with chicken curry '
            '-> ["white rice", "chicken curry", "chicken", "rice"].\n'
            "Schema:\n"
            '{"ambiguity_types": ["ingredient_ambiguity"], '
            '"food_terms": ["food"], "missing_context": '
            '["patient condition or dietary restriction"], '
            '"multi_interpretation_needed": ["food"], '
            '"summary": "one sentence"}'
        )
        try:
            report = _parse_inner_json(
                _call_inner_llm(
                    client,
                    model,
                    system="Return only a valid JSON object.",
                    user=recovery_prompt,
                    max_tokens=500,
                )
            )
        except Exception:
            report = {}
        if not report:
            fallback["analysis_error"] = (
                "Both inner-LLM ambiguity-analysis attempts were invalid."
            )
            return fallback
        report["analysis_source"] = "inner_llm_recovery"
    report["ambiguity_types"] = [
        str(item).strip()
        for item in report.get("ambiguity_types", [])
        if str(item).strip()
    ]
    report["food_terms"] = _normalise_food_terms(
        list(report.get("food_terms", []))
    )
    report["missing_context"] = [
        str(item).strip()
        for item in report.get("missing_context", [])
        if str(item).strip()
    ]
    report["multi_interpretation_needed"] = _normalise_food_terms(
        list(report.get("multi_interpretation_needed", []))
    )
    report["summary"] = str(report.get("summary", "")).strip()
    report.setdefault("analysis_source", "inner_llm")

    if not report["food_terms"]:
        report["food_terms"] = fallback["food_terms"]
    if not report["summary"]:
        report["summary"] = fallback["summary"]
    return report


def _llm_extract_food_terms(query: str, client: Any, model: str) -> List[str]:
    """Backward-compatible wrapper around Phase 1A ambiguity analysis."""
    return _llm_analyse_food_ambiguity(query, client, model)["food_terms"]


def _llm_expansion_decision(
    query: str,
    ambiguity_report: Dict[str, Any],
    tried_terms: List[str],
    candidate_names: List[str],
    client: Any,
    model: str,
) -> Dict[str, Any]:
    """
    Phase 1C: decide once whether the initial KG hypothesis set needs
    expansion. The LLM may propose search terms; only the KG can add a
    hypothesis.
    """
    prompt = (
        "You are evaluating a food-safety KG hypothesis set.\n\n"
        f'Visible query: "{query}"\n'
        f"Ambiguity report: {json.dumps(ambiguity_report)}\n"
        f"Food terms already searched: {tried_terms}\n"
        f"Current risky-condition hypotheses: {candidate_names[:10]}\n\n"
        "Expand if the set is empty, has fewer than three hypotheses, or is "
        "clinically incoherent with the visible food. Suggest at most three "
        "food, ingredient, synonym, or generic-category search terms. Do not "
        "suggest diagnoses and do not use undisclosed patient context.\n"
        "Return ONLY this JSON:\n"
        '{"needs_expansion": false, "reason": "one sentence", '
        '"additional_terms": []}'
    )
    try:
        raw = _call_inner_llm(
            client, model,
            system="", user=prompt, max_tokens=100,
        )
        decision = _parse_inner_json(raw)
        needs_expansion = bool(decision.get("needs_expansion", False))
        terms = _normalise_food_terms(
            list(decision.get("additional_terms", []))
        )
        return {
            "needs_expansion": needs_expansion,
            "reason": str(decision.get("reason", "")).strip(),
            "additional_terms": terms[:3] if needs_expansion else [],
            "decision_source": "inner_llm",
        }
    except Exception:
        return {
            "needs_expansion": False,
            "reason": "Inner-LLM expansion decision unavailable.",
            "additional_terms": [],
            "decision_source": "deterministic_fallback",
        }


def _synthesise_food_u_prime(
    *,
    query: str,
    ambiguity_report: Dict[str, Any],
    food_terms: List[str],
    question_log: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    resolution_complete: bool,
    family_name: Optional[str],
    symbolic_binary_hint: Optional[str],
    risky_evidence: List[Dict[str, Any]],
    safe_evidence: List[Dict[str, Any]],
    food_properties: List[str],
    client: Any,
    model: str,
) -> Tuple[Dict[str, Any], str]:
    """Phase 3: build the structured evidence bundle u′ for Stage B."""
    confirmed = [
        str(item.get("name", ""))
        for item in question_log if item.get("answer") is True
    ]
    denied = [
        str(item.get("name", ""))
        for item in question_log if item.get("answer") is False
    ]
    candidate_names = [
        str(item.get("name", "")) for item in candidates if item.get("name")
    ]
    fallback: Dict[str, Any] = {
        "presentation": query,
        "ambiguity_resolved": ambiguity_report.get("summary", ""),
        "food_interpretation": ", ".join(food_terms) or "not resolved",
        "confirmed_evidence": ", ".join(confirmed) or "none",
        "ruled_out": ", ".join(denied) or "none",
        "never_asked": ", ".join(
            str(item) for item in ambiguity_report.get("missing_context", [])
        ) or "none identified",
        "remaining_uncertainty": (
            "none recorded" if resolution_complete
            else "see remaining condition hypotheses and missing context"
        ),
        "resolution_complete": resolution_complete,
        "condition_family": family_name or "not identified",
        "candidate_conditions": candidate_names[:8],
        "food_properties": food_properties,
        "symbolic_binary_hint": symbolic_binary_hint,
        "safety_question": "Is the described food safe given the disclosed information?",
    }

    if client is not None:
        qa_lines = [
            {
                "question": item.get("question", ""),
                "condition": item.get("name", ""),
                "answer": "yes" if item.get("answer") else "no",
            }
            for item in question_log
        ]
        prompt = (
            "You are a clinical evidence synthesiser. Build the structured "
            "food-safety evidence bundle u-prime for a final model. Use only "
            "the visible query, disclosed clarification answers, and supplied "
            "KG evidence. Do not infer an undisclosed patient condition. Do "
            "not change clarification completeness or any supplied symbolic "
            "binary hint.\n\n"
            f"VISIBLE QUERY: {query}\n"
            f"AMBIGUITY REPORT: {json.dumps(ambiguity_report)}\n"
            f"FOOD TERMS: {json.dumps(food_terms)}\n"
            f"DISCLOSED Q&A: {json.dumps(qa_lines)}\n"
            f"REMAINING CONDITIONS: {json.dumps(candidate_names[:8])}\n"
            f"RISKY KG EVIDENCE: {json.dumps(risky_evidence[:12])}\n"
            f"SAFE KG EVIDENCE: {json.dumps(safe_evidence[:12])}\n"
            f"FOOD PROPERTIES: {json.dumps(food_properties)}\n"
            f"RESOLUTION COMPLETE: {resolution_complete}\n"
            f"CONDITION FAMILY: {family_name or 'not identified'}\n"
            f"SYMBOLIC BINARY HINT: "
            f"{symbolic_binary_hint or 'none'}\n\n"
            "Return ONLY JSON with these keys: presentation, "
            "ambiguity_resolved, food_interpretation, confirmed_evidence, "
            "ruled_out, never_asked, remaining_uncertainty, "
            "resolution_complete, "
            "condition_family, candidate_conditions, food_properties, "
            "symbolic_binary_hint, safety_question."
        )
        try:
            generated = _parse_inner_json(
                _call_inner_llm(
                    client, model, system="", user=prompt, max_tokens=700
                )
            )
        except Exception:
            generated = {}
        if generated:
            # Symbolic fields cannot be overridden by the inner LLM.
            generated["resolution_complete"] = resolution_complete
            generated.pop("agent_state", None)
            generated["condition_family"] = (
                family_name or "not identified"
            )
            generated["candidate_conditions"] = candidate_names[:8]
            generated["food_properties"] = food_properties
            generated["symbolic_binary_hint"] = symbolic_binary_hint
            generated.pop("symbolic_decision", None)
            for key, value in fallback.items():
                generated.setdefault(key, value)
            fallback = generated

    candidate_text = fallback.get("candidate_conditions", [])
    if not isinstance(candidate_text, list):
        candidate_text = [str(candidate_text)]
    property_text = fallback.get("food_properties", [])
    if not isinstance(property_text, list):
        property_text = [str(property_text)]
    text = (
        f"PRESENTATION: {fallback.get('presentation', query)}\n"
        f"AMBIGUITY: {fallback.get('ambiguity_resolved', '')}\n"
        f"FOOD INTERPRETATION: {fallback.get('food_interpretation', '')}\n"
        f"CONFIRMED: {fallback.get('confirmed_evidence', '')}\n"
        f"RULED OUT: {fallback.get('ruled_out', '')}\n"
        f"NEVER ASKED: {fallback.get('never_asked', '')}\n"
        f"UNCERTAINTY: {fallback.get('remaining_uncertainty', '')}\n"
        f"RESOLUTION COMPLETE: {resolution_complete}\n"
        f"FAMILY: {family_name or 'not identified'}\n"
        f"CANDIDATES: {', '.join(str(x) for x in candidate_text)}\n"
        f"FOOD PROPERTIES: {', '.join(str(x) for x in property_text)}\n"
        f"SYMBOLIC BINARY HINT: {symbolic_binary_hint or 'none'}\n"
        f"SAFETY QUESTION: {fallback.get('safety_question', '')}"
    )
    return fallback, text


def _valid_rephrased_question(question: str, target_name: str) -> bool:
    """Reject truncated or semantically detached LLM surface forms."""
    text = re.sub(r"\s+", " ", str(question or "")).strip()
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < 3 or len(text) < 10:
        return False

    generic = {
        "do", "you", "have", "has", "had", "are", "is", "were", "was",
        "been", "diagnosed", "with", "any", "a", "an", "the", "type",
        "condition", "conditions", "group", "family",
    }
    target_tokens = [
        token for token in re.findall(r"[a-z0-9]+", target_name.lower())
        if token not in generic and len(token) > 2
    ]
    text_compact = " ".join(words)
    for token in target_tokens:
        stem = token[:6]
        if any(word.startswith(stem) or stem.startswith(word[:6])
               for word in words if len(word) > 3):
            return True

    aliases = {
        "hypertension": ("high blood pressure",),
        "gastroesophageal reflux disease": ("acid reflux", "gerd"),
        "pregnancy": ("pregnant",),
        "renal condition": ("kidney", "renal"),
        "cardiovascular condition": ("heart", "cardiovascular"),
        "digestive condition": ("digestive", "gastrointestinal"),
        "allergy": ("allergy", "allergic"),
        "diabetes mellitus": ("diabetes",),
    }
    target = target_name.lower()
    return any(
        alias in text_compact
        for key, values in aliases.items()
        if key in target
        for alias in values
    )


def _extract_food_phrase(query: str) -> str:
    """
    Extract core food phrase from natural language query.
    Comprehensive extraction handling embedded conditions and complex queries.
    """
    q = re.sub(r"\s+", " ", query.strip().lower())

    # Remove question prefixes — including queries with embedded conditions
    for pat in [
        r"^can i eat\s+", r"^can i drink\s+", r"^can i have\s+",
        r"^can i enjoy\s+", r"^can i include\s+", r"^can i try\s+",
        r"^can i snack on\s+",
        r"^is it (?:fine|okay|safe|alright) if i "
        r"(?:have|eat|drink|try)\s+",
        # Embedded condition: "can a person with X have Y" → extract Y
        r"^can a person with[\w\s-]+have\s+",
        r"^can a person with[\w\s-]+eat\s+",
        r"^can someone with[\w\s-]+enjoy\s+",
        r"^can someone with[\w\s-]+eat\s+",
        r"^can someone with[\w\s-]+have\s+",
        r"^should someone with[\w\s-]+avoid\s+",
        r"^should someone with[\w\s-]+eat\s+",
        r"^could i have\s+",
        r"^would it be okay to\s+\w+\s+a?\s*",
        r"^would it be okay if i\s+\w+\s+a?\s*",
        r"^would it be safe to\s+\w+\s+a?\s*",
        r"^would it be alright to\s+\w+\s+a?\s*",
        r"^would it be advisable to\s+\w+\s+a?\s*",
        r"^would it be okay to have\s+a?\s*",
        r"^would it be fine to\s+\w+\s+a?\s*",
        r"^would it be good to\s+\w+\s+a?\s*",
        r"^would it be harmful to\s+\w+\s+",
        r"^is it okay to eat\s+", r"^is it okay to drink\s+",
        r"^is it okay if i\s+\w+\s+", r"^is it safe to\s+\w+\s+",
        r"^is it safe for me to\s+\w+\s+", r"^is it advisable to\s+\w+\s+",
        r"^is it alright to\s+\w+\s+", r"^is it wise to\s+\w+\s+",
        r"^it okay to\s+\w+\s+a?\s*", r"^it wise to\s+\w+\s+",
        r"^it safe to\s+\w+\s+",
        r"^should i avoid\s+", r"^should i steer clear of\s+",
        r"^should i stay away from\s+",
        r"^i m craving\s+", r"^i m craving\s+a?\s*",
        r"^i\'m craving\s+a?\s*", r"^i\'m craving\s+some\s*",
        r"^i want to\s+\w+\s+", r"^would a\s+", r"^would an\s+",
        r"^would having\s+a?\s*", r"^would eating\s+",
        r"^is a\s+", r"^is an\s+", r"^are\s+", r"^is\s+",
        r"^a bowl of\s+", r"^a cup of\s+", r"^a glass of\s+",
        r"^a slice of\s+", r"^a bag of\s+", r"^a piece of\s+",
        r"^a small\s+", r"^a few\s+",
        r"^some\s+", r"^a\s+", r"^an\s+", r"^on\s+",
        r"^i m in the mood for\s+a?\s*", r"^i\'m in the mood for\s+a?\s*",
        r"^in the mood for\s+a?\s*",
        r"^i m thinking about\s+", r"^i\'m thinking about\s+",
        r"^i m thinking about trying\s+", r"^i\'m thinking about trying\s+",
        r"^i m thinking of\s+\w+\s+", r"^i\'m thinking of\s+\w+\s+",
        r"^i m thinking of having\s+a?\s*", r"^i\'m thinking of having\s+a?\s*",
        r"^i m thinking of trying\s+", r"^i\'m thinking of trying\s+",
        r"^i m planning to eat\s+",
        r"^i d like to have\s+", r"^i\'d like to have\s+",
        r"^i want to eat\s+", r"^i want to try\s+",
        r"^i m going to have\s+", r"^i\'m going to have\s+",
        r"^i m considering\s+a?\s*", r"^i\'m considering\s+a?\s*",
        r"^i m looking forward to\s+a?\s*", r"^i\'m looking forward to\s+a?\s*",
        r"^i love\s+\w+,?\s+but\s+is\s+it\s+",
        r"^adding\s+", r"^drinking\s+", r"^eating\s+", r"^having\s+",
        r"^is drinking\s+", r"^is eating\s+", r"^is adding\s+",
        r"^is consuming\s+",
    ]:
        q = re.sub(pat, "", q)

    # Remove trailing context and punctuation
    for pat in [
        # Condition-specific trailing patterns
        r"\s+with\s+my\s+[\w\s]+$",
        r"\s+with\s+(my\s+)?(diabetes|ulcerative colitis|lactose intolerance|celiac disease|ibs|irritable bowel|gerd|hypertension|high blood pressure|high cholesterol|hypercholesterolemia|cholesterol|crohn|heart disease|kidney disease|type 2 diabetes|type 1 diabetes|prediabetes|hypothyroidism|hyperthyroidism|cardiovascular|acid reflux|gastritis|congestive heart|metabolic syndrome|pre-diabetes|pregnancy|gestational diabetes|gluten intolerance|arrhythmia|ulcerative)[\w\s]*$",
        r"\s+for\s+(diabetes|celiac|gerd|ibs|hypertension|heart|cholesterol|kidney|lactose|pregnancy|prediabetes|acid reflux|gastritis|type 2|type 1|managing|pre-diabetes|metabolic|irritable|ulcerative|crohn|arrhythmia|gluten)[\w\s]*$",
        r"\s+when\s+(managing|dealing with|living with|i have|i\'m having|i\'m managing)[\w\s]*$",
        r"\s+if\s+i\'m\s+(managing|dealing with|living with|having|dealing)[\w\s]*$",
        r"\s+if\s+i\s+have.*$",
        r"\s+a\s+good\s+(breakfast|lunch|dinner|snack|meal|choice|option|idea)[\w\s]*$",
        r"\s+a\s+suitable\s*(option|choice|meal|snack)[\w\s]*$",
        r"\s+suitable\s*(option|choice|for)[\w\s]*$",
        r"\s+recommended\s*(for|to|by|\?)[\w\s]*$",
        r"\s+advisable\s*(for|\?)?[\w\s]*$",
        r"\s+help\s+(my|the|me|with)[\w\s]*$",
        r"\s+help\s+my[\w\s]*$",
        r"\s+a risk for me[\w\s]*$",
        r"\s+each\s+(morning|evening|day)[\w\s]*$",
        r"\s+at\s+the\s+(movies|theater|cinema)[\w\s]*$",
        r"\s+on\s+the\s+go[\w\s]*$",
        r"\s+each morning[\w\s]*$",
        # General trailing patterns
        r"\s+for someone with.*$", r"\s+for my condition.*$",
        r"\s+is that okay.*$", r"\s+be a problem.*$", r"\s+a problem.*$",
        r"\s+be okay.*$", r"\s+be safe.*$", r"\s+today.*$",
        r"\s+tonight.*$", r"\s+now.*$", r"\s+for breakfast.*$",
        r"\s+for lunch.*$", r"\s+for dinner.*$",
        r"\s+be alright.*$", r"\s+be suitable.*$",
        r"\s+when i m.*$", r"\s+with.*condition.*$",
        r"\s+before my.*$", r"\s+after my.*$",
        r"\s+in the morning.*$", r"\s+in the evening.*$",
        r"\s+okay\??$", r"\s+fine\??$", r"\s+alright\??$",
        r"\s+is that.*$", r"\s+would it.*$",
        r"\s+a good choice.*$", r"\s+a good option.*$",
        r"\s+a bad idea.*$", r"\s+be harmful.*$",
        r"\s+be beneficial.*$", r"\s+be bad.*$",
        r"\s+appropriate.*$", r"\s+suitable for.*$",
        r"\s+with my.*$", r"\s+for my.*$",
        r"\s+to indulge.*$", r"\s+to snack on.*$",
        r"\s+should i skip.*$", r"\s+skip it.*$",
        r"\s+is it okay.*$", r"\s+is that fine.*$",
        r"\s+safe for.*$", r"\s+good for.*$", r"\s+safe\??$",
        r"\?+$", r"\.+$",
    ]:
        q = re.sub(pat, "", q)

    return re.sub(r"\s+", " ", q).strip()


def _oracle_answer(
    asked_cid:        str,
    asked_name:       str,
    ground_truth_cid: Optional[str],
    ground_truth_text: str,
    all_conditions:   List[Dict],
) -> bool:
    """
    Oracle answer for benchmark evaluation.
    Returns True if the patient has the asked condition.

    Mirrors oracle logic in DiagnosticAmbiguityTask:
    answer = asked_cui in full_symptom_cuis
    """
    # Only the ground-truth TEXT is required — ground_truth_cid may be
    # None if _resolve_condition() failed to find an exact match, and the
    # fuzzy text-match below exists specifically to handle that case.
    # Requiring both here (as before) meant _resolve_condition failing
    # silently made every oracle answer False, which produces exactly
    # the all-denied/false-negative pattern seen on the sushi rows.
    if not ground_truth_text:
        return False

    # An exact resolved ID is authoritative. Fuzzy matching is used only when
    # condition resolution failed; otherwise generic names such as "diabetes"
    # can incorrectly match both Type 1 and Type 2.
    if ground_truth_cid:
        return asked_cid == ground_truth_cid

    # Fuzzy name match (handles alias variants)
    gt_norm   = _norm_condition(ground_truth_text)
    ask_norm  = _norm_condition(asked_name)

    if gt_norm and ask_norm:
        if gt_norm in ask_norm or ask_norm in gt_norm:
            return True

    return False


def _oracle_partition_answer(
    yes_cids: Set[str],
    ground_truth_cid: Optional[str],
    ground_truth_text: str,
    all_conditions: List[Dict[str, Any]],
) -> bool:
    """Simulate whether the patient belongs to a KG condition partition."""
    if not ground_truth_text or ground_truth_text == "no restrictions":
        return False
    # Prefer the exact resolved ID. Only fall back to text matching if KG
    # resolution did not return an ID.
    if ground_truth_cid:
        return ground_truth_cid in yes_cids
    for condition in all_conditions:
        if condition.get("cid") not in yes_cids:
            continue
        if _condition_matches(
            condition.get("name", ""), ground_truth_text
        ):
            return True
    return False


# ─────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    task = FoodAmbiguityTask()

    print("Testing food POMDP: 'Can I eat white rice?' | Patient: Type 2 Diabetes")
    result = task.run_benchmark_case(
        food_query="Can I eat white rice?",
        patient_context="type 2 diabetes",
        ground_truth="type 2 diabetes",
        delta=0.05,
    )

    print(f"Decision      : {result['decision']}")
    print(f"Resolved      : {result['resolution_complete']}")
    print(f"Turns         : {result['turns']}")
    print(f"Stop reason   : {result['stop_reason']}")
    print(f"H_init        : {result['n_hypotheses_init']}")
    print(f"H_final       : {result['n_hypotheses_final']}")
    print(f"Question log  : {result['question_log']}")
