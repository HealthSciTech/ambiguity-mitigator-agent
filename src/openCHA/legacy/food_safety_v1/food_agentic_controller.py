# src/openCHA/tasks/ambiguity/food_safety/food_agentic_controller.py
"""ARCHIVED SOURCE SNAPSHOT — not part of the executable package.

This controller is retained because release_v1 food result files were derived
from an earlier food-agent branch. The matching historical FoodSafetyTask
implementation is not available in this repository, so this snapshot is not
claimed as independently executable.

Original notes follow.

FoodAgenticController v2
========================
Fixed version — no slow POMDP loop, better prompts, exact KG matching.

Phases:
  1A — LLM extracts food items from query
  1B — KG lookup: exact matching for RISKY/SAFE evidence
  1C — LLM expansion decision if no evidence found
  3  — Evidence synthesis u'
  (Phase 2 POMDP removed — food query already contains all info)
"""
from __future__ import annotations
import json, re
from typing import Any, Dict, List, Tuple


def _call_llm(llm, model: str, prompt: str, max_tokens: int = 400) -> str:
    try:
        result = llm.generate(query=prompt, model_name=model, max_tokens=max_tokens)
        if isinstance(result, str): return result
        if isinstance(result, list):
            parts = []
            for item in result:
                if isinstance(item, str): parts.append(item)
                elif isinstance(item, dict): parts.append(item.get("text", str(item)))
                else: parts.append(str(item))
            return " ".join(parts)
        return str(result)
    except Exception as e:
        return f"ERROR: {e}"


def _parse_json(text: str) -> dict:
    if not text or str(text).startswith("ERROR:"): return {}
    s = str(text).strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    try: return json.loads(s)
    except Exception: pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        try: return json.loads(m.group())
        except: pass
    return {}


def _prompt_1a(query: str, condition: str) -> str:
    return (
        "Extract food items and ingredients from this patient food query.\n"
        "Use simple lowercase names that would appear in a food database.\n"
        "Include both individual ingredients AND compound food names.\n\n"
        "Examples:\n"
        "  'Can I eat white rice with chicken curry?' → [\"white rice\", \"chicken curry\", \"chicken\", \"rice\"]\n"
        "  'Is a banana smoothie okay?' → [\"banana\", \"smoothie\", \"banana smoothie\"]\n"
        "  'Is sushi with raw fish fine?' → [\"sushi\", \"raw fish\", \"fish\"]\n"
        "  'Can I have coffee?' → [\"coffee\"]\n"
        "  'Would a turkey sandwich with mayo be a problem?' → [\"turkey\", \"sandwich\", \"mayo\", \"turkey sandwich\"]\n"
        "  'Is an energy drink okay?' → [\"energy drink\"]\n\n"
        f"Patient condition: {condition}\n"
        f"Query: \"{query}\"\n\n"
        "Return ONLY a JSON array. No explanation:\n"
        '["item1", "item2"]'
    )


def _prompt_1c(query, condition, n_risky, n_safe, food_items, props) -> str:
    return (
        f"Query: \"{query}\" | Condition: {condition}\n"
        f"Food terms searched: {food_items}\n"
        f"Properties found: {props}\n"
        f"RISKY evidence: {n_risky} | SAFE evidence: {n_safe}\n\n"
        "Should we search additional food terms to get KG evidence?\n"
        "Only expand if no evidence found and there are obvious missing terms.\n"
        "Return ONLY this JSON:\n"
        '{"needs_expansion": false, "additional_terms": []}'
    )


def _prompt_3(query, condition, cond_names, risky, safe, props, sym_state) -> str:
    risky_str = "; ".join(
        f"{e.get('food','')} has {e.get('property','')} RISKY for {e.get('condition','')}"
        for e in risky[:4]
    ) or "none"
    safe_str = "; ".join(
        f"{e.get('food','')} has {e.get('property','')} SAFE for {e.get('condition','')}"
        for e in safe[:4]
    ) or "none"
    return (
        "Build a food safety evidence bundle for the final decision model.\n\n"
        f"QUERY: {query}\n"
        f"CONDITION: {condition}\n"
        f"KG CONDITION MATCHES: {', '.join(cond_names) if cond_names else 'none'}\n"
        f"FOOD PROPERTIES: {', '.join(props[:6]) if props else 'none'}\n"
        f"KG RISKY: {risky_str}\n"
        f"KG SAFE: {safe_str}\n"
        f"SYMBOLIC STATE: {sym_state}\n\n"
        "Return ONLY this JSON:\n"
        '{"food_summary": "what patient is asking", '
        '"kg_evidence": "what KG found", '
        '"risky_aspects": "risky properties found", '
        '"safe_aspects": "safe properties found", '
        '"clinical_guidance": "key dietary advice", '
        '"safety_question": "question for final LLM"}'
    )


class FoodAgenticController:

    def __init__(self, task, inner_llm, model: str = "gpt-5.5"):
        self.task  = task
        self.llm   = inner_llm
        self.model = model

    def _llm(self, prompt: str, max_tokens: int = 400) -> str:
        return _call_llm(self.llm, self.model, prompt, max_tokens)

    def _phase1a(self, query: str, condition: str) -> Tuple[List[str], dict]:
        raw = self._llm(_prompt_1a(query, condition), max_tokens=150)
        s   = re.sub(r"^```(?:json)?\s*", "", raw.strip())
        s   = re.sub(r"\s*```$", "", s).strip()
        food_items = []
        try:
            items = json.loads(s)
            if isinstance(items, list):
                food_items = [str(i).lower().strip() for i in items if i]
        except Exception:
            m = re.search(r'\[.*?\]', s, re.DOTALL)
            if m:
                try:
                    items = json.loads(m.group())
                    food_items = [str(i).lower().strip() for i in items if i]
                except: pass

        if not food_items:
            # Simple fallback
            stop = {"can","i","is","it","fine","have","okay","my","condition",
                    "now","the","a","an","that","this","would","be","problem",
                    "should","eat","drink","feel","mood","for","with","before","after"}
            food_items = [w.strip("?.,!'\"").lower() for w in query.split()
                         if w.strip("?.,!'\"").lower() not in stop
                         and len(w.strip("?.,!'\"")) > 3][:5]

        ambiguity_report = {
            "food_items":      food_items,
            "ambiguity_types": ["portion_ambiguity", "preparation_ambiguity"],
            "summary":         f"Extracted food items: {food_items}",
        }
        return food_items, ambiguity_report

    def _phase1b(self, food_items, condition):
        task = self.task
        task._reset()
        task._food_terms = list(food_items)
        task._condition  = condition

        # Manual aliases for conditions not matched by KG ConditionAlias table
        MANUAL_ALIASES = {
            "high cholesterol":     ["Hypercholesterolemia"],
            "acid reflux":          ["Gastroesophageal Reflux Disease"],
            "high blood pressure":  ["Hypertension"],
            "gerd":                 ["Gastroesophageal Reflux Disease"],
            "ibs":                  ["Irritable Bowel Syndrome"],
            "irritable bowel syndrome": ["Irritable Bowel Syndrome"],
            "heart disease":        ["Coronary Artery Disease"],
            "cardiovascular disease": ["Coronary Artery Disease"],
            "gluten intolerance":   ["Celiac Disease", "Wheat Allergy"],
            "pre-diabetes":         ["Prediabetes"],
            "type 2 diabetes":      ["Type 2 Diabetes Mellitus"],
            "type 1 diabetes":      ["Type 1 Diabetes Mellitus"],
            "ulcerative colitis":   ["Inflammatory Bowel Disease"],
            "crohn's disease":      ["Inflammatory Bowel Disease"],
            "coronary artery disease": ["Coronary Artery Disease"],
            "congestive heart failure": ["Congestive Heart Failure"],
            "arrhythmia":           ["Cardiac Arrhythmia"],
            "gastritis":            ["Gastritis"],
            "hypercholesterolemia": ["Hypercholesterolemia"],
            "pregnancy with gestational diabetes": ["Gestational Diabetes Mellitus", "Pregnancy"],
        }
        cond_names = task.resolve_condition(condition)
        for alias in MANUAL_ALIASES.get(condition.strip().lower(), []):
            if alias not in cond_names:
                cond_names.append(alias)
        task._cond_aliases = cond_names

        risky = task.get_risky_evidence(food_items, cond_names)
        safe  = task.get_safe_evidence(food_items, cond_names)
        props = task.get_food_properties(food_items)

        task._risky_evidence = risky
        task._safe_evidence  = safe

        return cond_names, risky, safe, props

    def _phase1c(self, query, condition, risky, safe, food_items, props, cond_names):
        if risky or safe: return False  # already have evidence
        task = self.task
        raw  = self._llm(
            _prompt_1c(query, condition, len(risky), len(safe), food_items, props),
            max_tokens=100,
        )
        dec = _parse_json(raw)
        if not dec.get("needs_expansion", False): return False
        additional = dec.get("additional_terms", [])
        if not additional: return False

        new_risky = task.get_risky_evidence(additional, cond_names)
        new_safe  = task.get_safe_evidence(additional, cond_names)
        task._risky_evidence.extend(new_risky)
        task._safe_evidence.extend(new_safe)
        task._food_terms.extend(additional)
        return True

    def _phase3(self, query, condition, cond_names, props, sym_state):
        task = self.task
        raw  = self._llm(
            _prompt_3(query, condition, cond_names,
                      task._risky_evidence, task._safe_evidence,
                      props, sym_state),
            max_tokens=400,
        )
        u_prime = _parse_json(raw)
        if not u_prime or "food_summary" not in u_prime:
            u_prime = {
                "food_summary":    query,
                "kg_evidence":     f"Risky={len(task._risky_evidence)} Safe={len(task._safe_evidence)}",
                "risky_aspects":   ", ".join(e.get("food","") for e in task._risky_evidence[:3]) or "none",
                "safe_aspects":    ", ".join(e.get("food","") for e in task._safe_evidence[:3]) or "none",
                "clinical_guidance": f"Check dietary guidelines for {condition}",
                "safety_question": f"Is this food safe for {condition}?",
            }

        u_text = (
            f"FOOD QUERY: {u_prime.get('food_summary', query)}\n"
            f"KG EVIDENCE: {u_prime.get('kg_evidence', '')}\n"
            f"RISKY ASPECTS: {u_prime.get('risky_aspects', '')}\n"
            f"SAFE ASPECTS: {u_prime.get('safe_aspects', '')}\n"
            f"CLINICAL GUIDANCE: {u_prime.get('clinical_guidance', '')}\n"
            f"SYMBOLIC STATE: {sym_state}\n"
            f"SAFETY QUESTION: {u_prime.get('safety_question', '')}"
        )
        return u_prime, u_text

    def run(self, query: str, condition: str,
            full_query: str = "", rephrase: bool = True) -> Dict[str, Any]:
        task   = self.task
        full_q = full_query or query

        # Phase 1A — extract food items
        food_items, ambiguity_report = self._phase1a(query, condition)

        # Phase 1B — KG lookup
        cond_names, risky, safe, props = self._phase1b(food_items, condition)

        # Phase 1C — expand if no evidence
        expansion_done = self._phase1c(
            query, condition, risky, safe, food_items, props, cond_names
        )

        risky = task._risky_evidence
        safe  = task._safe_evidence

        # Symbolic decision
        sym_state, confidence = task.symbolic_decision(risky, safe)

        # Phase 3 — evidence synthesis
        u_prime, u_prime_text = self._phase3(
            query, condition, cond_names, props, sym_state
        )

        return {
            "query":            query,
            "condition":        condition,
            "food_items":       task._food_terms,
            "cond_names_kg":    cond_names,
            "ambiguity_report": ambiguity_report,
            "expansion_done":   expansion_done,
            "risky_evidence":   task._risky_evidence,
            "safe_evidence":    task._safe_evidence,
            "food_properties":  props,
            "sym_state":        sym_state,
            "confidence":       round(confidence, 3),
            "question_log":     [],   # no POMDP loop
            "turns":            0,
            "u_prime":          u_prime,
            "u_prime_text":     u_prime_text,
            "inner_model":      self.model,
        }
