# src/openCHA/tasks/ambiguity/agentic_ambiguity_controller.py
"""
Ambiguity-Aware Neuro-Symbolic Agent
=====================================
Phases:
  1A — Inner LLM diagnoses ambiguity type in raw query
  1B — Multi-interpretation KG retrieval (top-3 CUIs for vague symptoms)
  1C — Inner LLM decides if H(0) needs expansion (one time only)
  2  — Symbolic POMDP loop (LLM rephrases questions only)
  3  — Inner LLM builds structured evidence bundle u'
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


# ── LLM call ─────────────────────────────────────────────────────────────────

def _call_llm(llm, model: str, prompt: str, max_tokens: int = 500) -> str:
    """
    Call inner LLM via openCHA BaseLLM.generate().
    Handles all response formats robustly.
    """
    try:
        result = llm.generate(
            query=prompt,
            model_name=model,
            max_tokens=max_tokens,
        )
        # Handle different return types
        if isinstance(result, str):
            return result
        if isinstance(result, list):
            # List of content blocks
            parts = []
            for item in result:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("text", str(item)))
                else:
                    parts.append(str(item))
            return " ".join(parts)
        return str(result)
    except Exception as e:
        return f"ERROR: {e}"


def _parse_json(text: str) -> dict:
    """
    Robustly parse JSON from LLM output.
    Handles markdown fences, extra text before/after JSON.
    """
    if not text or text.startswith("ERROR:"):
        return {}

    s = str(text).strip()

    # Strip markdown fences
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    s = s.strip()

    # Try direct parse
    try:
        return json.loads(s)
    except Exception:
        pass

    # Find JSON object in text
    match = re.search(r"\{.*\}", s, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass

    return {}


# ── Prompts ───────────────────────────────────────────────────────────────────

def _prompt_ambiguity_diagnosis(query: str) -> str:
    return (
        "You are a clinical ambiguity analyst. "
        "Read this patient query and identify ambiguity types.\n\n"
        f'Patient query: "{query}"\n\n'
        "Check for:\n"
        "- symptom_ambiguity: vague terms like tired, discomfort, pain\n"
        "- temporal_ambiguity: no duration or onset stated\n"
        "- severity_ambiguity: no intensity information\n"
        "- missing_context: medications, pregnancy, allergies not stated\n\n"
        "Return ONLY this JSON with no other text:\n"
        '{"ambiguity_types": ["type1"], '
        '"vague_symptoms": ["symptom1"], '
        '"missing_context": ["context1"], '
        '"multi_interpretation_needed": ["symptom1"], '
        '"summary": "one sentence"}'
    )


def _prompt_expansion_decision(
    query: str,
    ambiguity_report: dict,
    candidates: List[str],
    n_candidates: int,
) -> str:
    cand_str = ", ".join(candidates[:8]) if candidates else "none"
    vague    = ambiguity_report.get("vague_symptoms", [])
    missing  = ambiguity_report.get("missing_context", [])
    return (
        "You are a clinical hypothesis space evaluator.\n\n"
        f"Initial KG search returned {n_candidates} candidate diagnoses.\n"
        f'Patient query: "{query}"\n'
        f"Ambiguity: vague symptoms={vague}, missing context={missing}\n"
        f"Current candidates: {cand_str}\n\n"
        "Expansion needed if: fewer than 3 candidates, or clinically incoherent set.\n"
        "If expanding: suggest 1-3 SYMPTOM concept names (not diagnoses).\n\n"
        "Return ONLY this JSON with no other text:\n"
        '{"needs_expansion": false, "reason": "one sentence", '
        '"additional_concepts": []}'
    )


def _prompt_rephrase(
    cui_name: str,
    conversation: str,
    confirmed: List[str],
) -> str:
    confirmed_str = ", ".join(confirmed[:3]) if confirmed else "none"
    return (
        f'Convert "{cui_name}" into a clear empathetic yes/no question '
        f"for a patient. Simple language. Under 20 words. "
        f"Context: {conversation[:100]}. Already confirmed: {confirmed_str}. "
        "Return ONLY the question."
    )


def _prompt_synthesise_evidence(
    query: str,
    ambiguity_report: dict,
    question_log: List[dict],
    candidates: List[str],
    agent_state: str,
    family_name: str,
) -> str:
    qa_lines = []
    for q in question_log:
        ans = "YES" if q.get("present") else "NO"
        qa_lines.append(f"  {q.get('question', q.get('name',''))}: {ans}")
    qa_str   = "\n".join(qa_lines) if qa_lines else "  none"
    confirmed = [q["name"] for q in question_log if q.get("present")]
    denied    = [q["name"] for q in question_log if not q.get("present")]
    cand_str  = ", ".join(candidates[:6])

    return (
        "You are a clinical evidence synthesiser. "
        "Build a structured evidence bundle for the final diagnostic model.\n\n"
        f"PATIENT QUERY: {query}\n"
        f"AMBIGUITY: {ambiguity_report.get('summary', 'not analysed')}\n"
        f"Q&A LOG:\n{qa_str}\n"
        f"CONFIRMED: {', '.join(confirmed) if confirmed else 'none'}\n"
        f"DENIED: {', '.join(denied) if denied else 'none'}\n"
        f"CANDIDATES: {cand_str}\n"
        f"AGENT STATE: {agent_state}\n"
        f"CLINICAL FAMILY: {family_name or 'not identified'}\n\n"
        "Return ONLY this JSON with no other text:\n"
        '{"presentation": "what patient presented with", '
        '"ambiguity_resolved": "how ambiguity was addressed", '
        '"confirmed_evidence": "confirmed findings and implication", '
        '"ruled_out": "denied findings and what they exclude", '
        '"never_asked": "important info not collected", '
        '"remaining_uncertainty": "what is still uncertain", '
        '"agent_state": "' + agent_state + '", '
        '"clinical_family": "' + (family_name or "not identified") + '", '
        '"candidate_diagnoses": ' + json.dumps(candidates[:6]) + ', '
        '"clinical_question": "question for final model"}'
    )


# ── Controller ────────────────────────────────────────────────────────────────

class AgenticAmbiguityController:
    """
    Ambiguity-Aware Neuro-Symbolic Agent.

    Adds Phases 1A, 1B, 1C, 3 on top of DiagnosticAmbiguityTask.
    The symbolic layer (task) still controls all math:
      KG queries, IG, Bayes, stopping, state assignment.
    """

    ALGORITHM_VERSION = "diagnostic-agent-release-v1-compat-2026-07"

    def __init__(
        self,
        task,
        inner_llm,
        model: str = "gpt-5.5",
        max_turns: int = 5,
        legacy_multi_interpretation: bool = True,
        legacy_expansion_as_present: bool = True,
    ):
        self.task  = task
        self.llm   = inner_llm
        self.model = model
        self.max_turns = max(1, int(max_turns))
        # These compatibility switches preserve the behavior used by the
        # frozen release_v1 results. They are recorded in every output row.
        # New clinical deployments should set both to False: alternative
        # lexical mappings and LLM-suggested expansion terms are not confirmed
        # patient findings.
        self.legacy_multi_interpretation = legacy_multi_interpretation
        self.legacy_expansion_as_present = legacy_expansion_as_present

    def _llm(self, prompt: str, max_tokens: int = 500) -> str:
        return _call_llm(self.llm, self.model, prompt, max_tokens)

    # ── Phase 1A ─────────────────────────────────────────────────────────────

    def _phase1a_diagnose_ambiguity(self, query: str) -> dict:
        raw    = self._llm(_prompt_ambiguity_diagnosis(query), max_tokens=200)
        report = _parse_json(raw)
        if not report or "ambiguity_types" not in report:
            # Fallback — basic analysis without LLM
            report = {
                "ambiguity_types":               ["symptom_ambiguity"],
                "vague_symptoms":                [],
                "missing_context":               [],
                "multi_interpretation_needed":   [],
                "summary":                       "basic ambiguity detected",
                "raw_llm":                       raw[:200],
            }
        return report

    # ── Phase 1B ─────────────────────────────────────────────────────────────

    def _phase1b_build_h0(
        self,
        symptoms: List[str],
        ambiguity_report: dict,
    ) -> Tuple[List[str], List[str]]:
        """
        Multi-interpretation hypothesis construction.
        Vague symptoms → top-3 CUIs. Clear symptoms → top-1 CUI.
        H(0) = union of all retrieved diagnoses, capped at 30.
        """
        task = self.task
        task._reset()

        resolved_names: List[str] = []
        vague = {v.lower() for v in ambiguity_report.get("multi_interpretation_needed", [])}

        for sx in symptoms:
            sx_norm = sx.strip().lower()
            limit   = 3 if any(v in sx_norm for v in vague) or len(sx_norm.split()) <= 2 else 1
            hits    = task._resolve_symptom(sx, limit=limit)
            selected_hits = (
                hits if self.legacy_multi_interpretation else hits[:1]
            )
            for cui, name, score in selected_hits:
                if cui not in task._present:
                    task._present.add(cui)
                    if name not in resolved_names:
                        resolved_names.append(name)

        task._refresh()

        # Cap at 30
        if len(task._candidates) > 30:
            task._candidates = task._candidates[:30]

        return resolved_names, list(task._present)

    # ── Phase 1C ─────────────────────────────────────────────────────────────

    def _phase1c_expansion_decision(
        self,
        query: str,
        ambiguity_report: dict,
    ) -> bool:
        """
        One LLM call. One time only.
        LLM decides if H(0) needs expansion.
        After this: H(0) frozen permanently.
        """
        task        = self.task
        candidates  = [c["name"] for c in task._candidates[:8]]
        n_candidates = len(task._candidates)

        raw      = self._llm(
            _prompt_expansion_decision(query, ambiguity_report, candidates, n_candidates),
            max_tokens=150,
        )
        decision = _parse_json(raw)

        if not decision.get("needs_expansion", False):
            return False

        additional = decision.get("additional_concepts", [])
        if not additional:
            return False
        if not self.legacy_expansion_as_present:
            # Expansion concepts are hypotheses suggested by an LLM, not
            # observations supplied by the patient. Do not add them to the
            # confirmed-present set in the safer non-legacy mode.
            return False

        expanded = False
        for concept in additional[:3]:
            hits = task._resolve_symptom(concept, limit=2)
            for cui, name, score in hits:
                if cui not in task._present:
                    task._present.add(cui)
                    expanded = True

        if expanded:
            task._refresh()
            if len(task._candidates) > 30:
                task._candidates = task._candidates[:30]

        return expanded

    # ── Phase 2 ───────────────────────────────────────────────────────────────

    def _phase2_pomdp_loop(
        self,
        full_symptoms: List[str],
        resolved_names: List[str],
        conversation: str,
        delta: float = 0.05,
        rephrase: bool = True,
    ) -> Tuple[str, str, str]:
        """
        Symbolic POMDP clarification loop.
        LLM rephrases questions only.
        IG, Bayes, stopping, state assignment all symbolic.
        """
        from openCHA.tasks.ambiguity.diagnostic_ambiguity_task import (
            _belief_init, _belief_update, _max_belief,
        )

        task = self.task

        full_symptom_cuis = task._expand_full_symptom_cuis(
            full_symptoms=full_symptoms,
            resolved_names=resolved_names,
        )

        task._belief = _belief_init(task._candidates)

        stop_reason = "single"

        while True:
            if len(task._question_log) >= self.max_turns:
                stop_reason = "max_turns"
                break

            should_stop, reason = task._should_stop_pomdp(delta)
            if should_stop:
                stop_reason = reason
                break

            question_pool = task._score_question_pool(
                alpha_risk=0.0,
                lambda_cost=0.0,
            )
            if not question_pool:
                stop_reason = "zero_ig"
                break

            selected  = question_pool[0]
            ask_cui   = selected["cui"]
            ask_name  = selected["name"]
            best_ig   = selected["ig"]

            # LLM rephrases question surface form only
            if rephrase:
                confirmed = [q["name"] for q in task._question_log if q.get("present")]
                q_text = self._llm(
                    _prompt_rephrase(ask_name, conversation, confirmed),
                    max_tokens=50,
                ).strip()
                if not q_text or len(q_text) < 5:
                    q_text = f"Do you also have {ask_name}?"
                if "?" not in q_text:
                    q_text += "?"
            else:
                q_text = f"Do you also have {ask_name}?"

            # Oracle answer
            answer = ask_cui in full_symptom_cuis

            if answer:
                task._present.add(ask_cui)
            else:
                task._absent.add(ask_cui)

            # Symbolic Bayes update
            task._belief = _belief_update(
                task._belief, task._candidates, ask_cui, answer
            )

            # Keep H(0) frozen — renormalise only
            surviving = {c["cui"] for c in task._candidates}
            task._belief = {
                cui: p for cui, p in task._belief.items()
                if cui in surviving
            }
            total = sum(task._belief.values())
            if total > 0:
                task._belief = {
                    cui: p / total for cui, p in task._belief.items()
                }
            else:
                task._belief = _belief_init(task._candidates)

            task._question_log.append({
                "cui":             ask_cui,
                "name":            ask_name,
                "question":        q_text,
                "present":         answer,
                "ig":              round(best_ig, 4),
                "max_b":           round(_max_belief(task._belief), 4),
                "question_source": "agentic_symbolic_ig",
            })
            task._asked.append(ask_cui)

        # Symbolic state assignment
        agent_state, family_cui, family_name = task._assign_agent_state(
            stop_reason, delta
        )

        return stop_reason, agent_state or "ABSTAIN", family_name or ""

    # ── Phase 3 ───────────────────────────────────────────────────────────────

    def _phase3_synthesise_u_prime(
        self,
        query: str,
        ambiguity_report: dict,
        agent_state: str,
        family_name: str,
    ) -> Tuple[dict, str]:
        """
        Inner LLM builds structured evidence bundle u'.
        Always happens after stopping. Not a choice.
        """
        task            = self.task
        candidate_names = [c["name"] for c in task._candidates[:8]]

        raw     = self._llm(
            _prompt_synthesise_evidence(
                query=query,
                ambiguity_report=ambiguity_report,
                question_log=list(task._question_log),
                candidates=candidate_names,
                agent_state=agent_state,
                family_name=family_name,
            ),
            max_tokens=600,
        )
        u_prime = _parse_json(raw)

        if not u_prime:
            confirmed = [q["name"] for q in task._question_log if q.get("present")]
            denied    = [q["name"] for q in task._question_log if not q.get("present")]
            u_prime   = {
                "presentation":          query,
                "ambiguity_resolved":    ambiguity_report.get("summary", ""),
                "confirmed_evidence":    ", ".join(confirmed) if confirmed else "none",
                "ruled_out":             ", ".join(denied) if denied else "none",
                "never_asked":           "not analysed",
                "remaining_uncertainty": "see candidate list",
                "agent_state":           agent_state,
                "clinical_family":       family_name or "not identified",
                "candidate_diagnoses":   candidate_names[:6],
                "clinical_question":     "Which diagnosis best fits this presentation?",
            }

        u_prime_text = (
            f"PRESENTATION: {u_prime.get('presentation', query)}\n"
            f"AMBIGUITY: {u_prime.get('ambiguity_resolved', '')}\n"
            f"CONFIRMED: {u_prime.get('confirmed_evidence', '')}\n"
            f"RULED OUT: {u_prime.get('ruled_out', '')}\n"
            f"NEVER ASKED: {u_prime.get('never_asked', '')}\n"
            f"UNCERTAINTY: {u_prime.get('remaining_uncertainty', '')}\n"
            f"STATE: {agent_state}\n"
            f"FAMILY: {u_prime.get('clinical_family', '')}\n"
            f"CANDIDATES: {', '.join(u_prime.get('candidate_diagnoses', []))}\n"
            f"CLINICAL QUESTION: {u_prime.get('clinical_question', '')}"
        )

        return u_prime, u_prime_text

    # ── Main run ──────────────────────────────────────────────────────────────

    def run(
        self,
        remaining_symptoms: List[str],
        full_symptoms: List[str],
        conversation: str,
        ground_truth: str,
        delta: float = 0.05,
        rephrase: bool = True,
    ) -> Dict[str, Any]:
        from openCHA.tasks.ambiguity.diagnostic_ambiguity_task import (
            _max_belief, _top_belief_cui, _entropy_from_probs, _uniform_entropy,
        )

        task = self.task

        # Phase 1A
        ambiguity_report = self._phase1a_diagnose_ambiguity(conversation)

        # Phase 1B
        resolved_names, all_present_cuis = self._phase1b_build_h0(
            remaining_symptoms, ambiguity_report
        )

        # Phase 1C
        expansion_done = self._phase1c_expansion_decision(
            conversation, ambiguity_report
        )
        # H(0) now frozen

        n_init_final = len(task._candidates)
        candidates_init = [
            {"name": c["name"], "score": round(c["score"], 4)}
            for c in task._candidates[:10]
        ]

        # Phase 2
        stop_reason, agent_state, family_name = self._phase2_pomdp_loop(
            full_symptoms=full_symptoms,
            resolved_names=resolved_names,
            conversation=conversation,
            delta=delta,
            rephrase=rephrase,
        )

        # Phase 3
        u_prime, u_prime_text = self._phase3_synthesise_u_prime(
            query=conversation,
            ambiguity_report=ambiguity_report,
            agent_state=agent_state,
            family_name=family_name,
        )

        # Build output
        posterior        = task._posterior_ranked_candidates()
        entropy_final    = _entropy_from_probs([
            task._belief.get(c["cui"], 0.0) for c in task._candidates
        ])
        max_belief_final = round(_max_belief(task._belief), 4)
        top_cui_final    = _top_belief_cui(task._belief)
        top_name_final   = task._name(top_cui_final) if top_cui_final else ""

        family_cui = None
        if agent_state in ("ANSWER", "PARTIAL") and top_cui_final:
            try:
                fc, fn = task._get_family(top_cui_final)
                family_cui = fc
            except Exception:
                pass

        candidates_final = [
            {
                "name":   c["name"],
                "score":  round(c["score"], 4),
                "belief": round(c.get("belief", 0.0), 4),
            }
            for c in posterior[:10]
        ]

        return {
            "ground_truth":              ground_truth,
            "conversation":              conversation,
            "remaining_symptoms":        remaining_symptoms,
            "full_symptoms":             full_symptoms,
            "resolved_initial_symptoms": resolved_names,
            "ambiguity_report":          ambiguity_report,
            "expansion_done":            expansion_done,
            "u_prime":                   u_prime,
            "u_prime_text":              u_prime_text,
            "clarified_query":           u_prime_text,
            "agent_state":               agent_state,
            "family_cui":                family_cui,
            "family_name":               family_name,
            "max_belief":                max_belief_final,
            "top_candidate":             top_name_final,
            "n_hypotheses_init":         n_init_final,
            "n_hypotheses_final":        sum(
                1 for c in task._candidates
                if task._belief.get(c["cui"], 0.0) > 0.0
            ),
            "entropy_init":  round(_uniform_entropy(n_init_final), 4),
            "entropy_final": round(entropy_final, 4),
            "candidates_init":   candidates_init,
            "candidates_final":  candidates_final,
            "turns":       len(task._question_log),
            "stop_reason": stop_reason,
            "abstained":   agent_state == "ABSTAIN",
            "question_log": list(task._question_log),
            "inner_model": self.model,
            "agentic":     True,
            "algorithm_version": self.ALGORITHM_VERSION,
            "max_turns_config": self.max_turns,
            "legacy_multi_interpretation": (
                self.legacy_multi_interpretation
            ),
            "legacy_expansion_as_present": (
                self.legacy_expansion_as_present
            ),
        }
