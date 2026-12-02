"""ARCHIVED diagnostic prototype.

This locked GPT-4-era runner is retained for provenance and is not part of the
supported release workflow.

test_locked_gpt4_run.py
-----------------------
POMDP ambiguity-mitigation agent evaluation on the test set.

Agent states:
    ANSWER  — belief concentrated (max_b > 0.95), pass to LLM
    PARTIAL — IG=0, family consensus found, pass to LLM with family hint
    ABSTAIN — IG=0, no family consensus; official output is ABSTAIN, but LLM fallback is recorded for analysis

Stopping is governed by two parameter-free conditions (no t_max, no epsilon):
    1. max(b) > 1 - delta   (Howard 1966, delta=0.05)
    2. IG = 0               (VOI theory)
"""

import ast
import json
import os
import re
import math
from pathlib import Path

import pandas as pd
from openai import OpenAI
from openCHA.tasks.ambiguity.diagnostic_ambiguity_task import DiagnosticAmbiguityTask


BASE_DIR = Path(__file__).resolve().parents[3]

TEST_CSV = BASE_DIR / "data" / "test_patient_dx_symptoms.csv"
OUT_CSV  = BASE_DIR / "results" / "diagnostic_ambiguity_task" / \
           os.getenv("OUTPUT_CSV_NAME", "test_pomdp_outputs.csv")

MODEL     = "gpt-4o"
DELTA     = 0.05        # Clinical significance threshold (Howard 1966)
MAX_ROWS  = None
REPHRASE_QUESTIONS = False

# Agentic proposal-verification settings.
# Default is controller-only to preserve your locked existing results.
USE_LLM_PROPOSAL = os.getenv("USE_LLM_PROPOSAL", "0").lower() in {"1", "true", "yes"}
PROPOSAL_MODEL = os.getenv("PROPOSAL_MODEL", MODEL)
ALPHA_RISK = float(os.getenv("ALPHA_RISK", "0.0"))
LAMBDA_COST = float(os.getenv("LAMBDA_COST", "0.0"))


# ─────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────

def uniform_entropy(n: int) -> float:
    return math.log2(n) if n > 1 else 0.0


def parse_list(x):
    if isinstance(x, list):
        return x
    if pd.isna(x):
        return []
    try:
        val = ast.literal_eval(str(x))
        if isinstance(val, list):
            return [str(v).strip() for v in val if str(v).strip()]
    except Exception:
        pass
    return []


def candidate_names(items):
    out = []
    for item in items:
        if isinstance(item, dict) and item.get("name"):
            out.append(str(item["name"]))
        elif isinstance(item, str):
            out.append(str(item))
    return out


def strip_code_fences(text: str) -> str:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def normalize_diag_list(preds):
    cleaned = []
    seen    = set()
    for p in preds:
        p   = str(p).strip()
        key = p.lower()
        if p and key not in seen:
            cleaned.append(p)
            seen.add(key)
    return cleaned[:5]


# ─────────────────────────────────────────────────────────
# LLM prompts — one per agent state
# ─────────────────────────────────────────────────────────

def build_prompt_answer(
    conversation:    str,
    clarified_query: str,
    candidates_final,
    candidates_init,
) -> str:
    """
    ANSWER state: belief is concentrated.
    LLM receives clarified query + KG candidates.
    """
    final_names = candidate_names(candidates_final)
    init_names  = candidate_names(candidates_init)
    cand_block  = final_names if final_names else init_names
    cand_text   = ", ".join(cand_block[:10]) if cand_block else "None available"

    return f"""
You are a careful clinical diagnostic reasoning assistant.

The ambiguity-resolution agent has clarified the case and produced candidate
diagnoses from a knowledge graph. The KG candidates are useful evidence, but
they may contain noisy or clinically inconsistent diagnoses.

Your task:
1. Choose the single most likely diagnosis.
2. Return a ranked top-5 list.

Decision rules:
- Use the original conversation and clarified symptoms as the strongest evidence.
- Prefer KG candidates when they are clinically consistent with the symptom pattern.
- Use the exact diagnosis name from the KG candidate list whenever possible.
- Do NOT invent broader or alternative diagnosis names if a matching KG candidate exists.
- Do NOT choose a KG candidate as top-1 if it is clinically unrelated to the conversation.
- If the KG contains an unrelated diagnosis but other KG candidates are clinically plausible, choose the plausible KG candidate.
- Only choose outside the KG candidate list if all KG candidates are clearly clinically inconsistent.
- Be conservative and clinically reasonable.

Return ONLY valid JSON with this exact schema:
{{
  "prediction_top1": "single diagnosis name",
  "prediction_top5": ["diag1", "diag2", "diag3", "diag4", "diag5"],
  "brief_reason": "one short sentence explaining the choice"
}}

Original conversation:
{conversation}

Clarified case summary:
{clarified_query}

Knowledge-graph candidate diagnoses:
{cand_text}

Return the JSON only.
""".strip()


def build_prompt_partial(
    conversation:    str,
    clarified_query: str,
    candidates_final,
    candidates_init,
    family_name:     str,
) -> str:
    """
    PARTIAL state: IG=0, family consensus found.
    LLM receives clarified query + family constraint + KG candidates.
    """
    final_names = candidate_names(candidates_final)
    init_names  = candidate_names(candidates_init)
    cand_block  = final_names if final_names else init_names
    cand_text   = ", ".join(cand_block[:10]) if cand_block else "None available"

    return f"""
You are a careful clinical diagnostic reasoning assistant.

The ambiguity-resolution agent could not fully distinguish between diagnoses,
but it identified a possible clinical family: "{family_name}".

Your task:
1. Choose the most likely diagnosis.
2. 
Important clinical ranking rule:
When viral sinusitis and acute bacterial sinusitis are both candidate diagnoses, prefer viral sinusitis unless the clarification answers specifically support bacterial etiology, such as prolonged symptoms, severe fever, double worsening, focal facial pain, or purulent discharge. Acute sinus infections are usually viral.

Candidate constraint:
Choose only from the provided KG candidate diagnoses.
Return the exact candidate name.
Do not invent a new diagnosis.

Return a ranked top-5 list.

Decision rules:
- Use the original conversation and clarified symptoms as the strongest evidence.
- Use the clinical family as helpful context, but do not blindly follow it if it conflicts with the symptoms.
- Prefer KG candidates when they are clinically consistent with the symptom pattern.
- Use the exact diagnosis name from the KG candidate list whenever possible.
- Do NOT invent broader or alternative diagnosis names if a matching KG candidate exists.
- Do NOT choose a clinically unrelated diagnosis as top-1.
- Only choose outside the KG candidate list if all KG candidates are clearly clinically inconsistent.
- Be conservative and clinically reasonable.

Return ONLY valid JSON with this exact schema:
{{
  "prediction_top1": "single diagnosis name",
  "prediction_top5": ["diag1", "diag2", "diag3", "diag4", "diag5"],
  "brief_reason": "one short sentence explaining the choice"
}}

Original conversation:
{conversation}

Clarified case summary:
{clarified_query}

Clinical family:
{family_name}

Knowledge-graph candidate diagnoses:
{cand_text}

Return the JSON only.
""".strip()


def build_prompt_abstain_fallback(
    conversation:    str,
    clarified_query: str,
    candidates_init,
) -> str:
    """
    ABSTAIN state fallback: agent could not resolve ambiguity.
    LLM receives initial candidates only.
    Used only to measure what GPT would have said.
    Primary output for ABSTAIN cases is still "ABSTAIN".
    """
    init_names = candidate_names(candidates_init)
    cand_text  = ", ".join(init_names[:10]) if init_names else "None available"

    return f"""
You are a careful clinical diagnostic reasoning assistant.

The ambiguity-resolution agent ABSTAINED because the available information was
insufficient to make a reliable official diagnosis. Your answer will be stored
only as a fallback analysis and will NOT be counted as the official system
prediction.

Your task:
1. Give the most likely diagnosis based on the limited information.
2. Return a ranked top-5 list.
3. Be conservative and acknowledge uncertainty.

Decision rules:
- Use the original conversation as the strongest evidence.
- Prefer the exact KG candidate name when clinically plausible.
- Do NOT invent a broader diagnosis name if a matching KG candidate exists.
- If KG candidates are noisy, choose the most clinically plausible diagnosis, but keep the name specific and dataset-style.
- Avoid unusual or unrelated diagnoses unless symptoms clearly support them.
Return ONLY valid JSON with this exact schema:
{{
  "prediction_top1": "single diagnosis name",
  "prediction_top5": ["diag1", "diag2", "diag3", "diag4", "diag5"],
  "brief_reason": "one short sentence explaining the uncertainty"
}}

Original conversation:
{conversation}

Clarified case summary:
{clarified_query}

Initial KG candidates:
{cand_text}

Return the JSON only.
""".strip()


# ─────────────────────────────────────────────────────────
# LLM call
# ─────────────────────────────────────────────────────────

def call_llm(client: OpenAI, prompt: str):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=250,
    )
    raw         = resp.choices[0].message.content.strip()
    parsed_text = strip_code_fences(raw)

    prediction_top1 = ""
    prediction_top5 = []

    try:
        obj             = json.loads(parsed_text)
        prediction_top1 = str(obj.get("prediction_top1", "")).strip()
        prediction_top5 = normalize_diag_list(obj.get("prediction_top5", []))
    except Exception:
        prediction_top1 = parsed_text
        prediction_top5 = []

    return raw, prediction_top1, prediction_top5


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    neo4j_pass = os.getenv("NEO4J_PASSWORD", "")  # set NEO4J_PASSWORD env var

    client = OpenAI(api_key=api_key)
    task   = DiagnosticAmbiguityTask(password=neo4j_pass, llm_client=client)

    df = pd.read_csv(TEST_CSV)
    if MAX_ROWS is not None:
        df = df.head(MAX_ROWS)

    print(f"Loaded test rows  : {len(df)}")
    print(f"Model             : {MODEL}")
    print(f"Delta (VOI)       : {DELTA}  → acts when P(dx) > {1-DELTA:.0%}")
    print(f"Stopping          : max(b) > {1-DELTA} OR IG = 0  [no t_max, no epsilon]")
    print(f"LLM proposal mode : {USE_LLM_PROPOSAL}")
    print(f"Proposal model    : {PROPOSAL_MODEL}")
    print(f"alpha_risk        : {ALPHA_RISK}")
    print(f"lambda_cost       : {LAMBDA_COST}")
    print(f"Output CSV        : {OUT_CSV}")

    rows_out = []

    # State counters for progress reporting
    state_counts = {"ANSWER": 0, "PARTIAL": 0, "ABSTAIN": 0}

    for i, row in df.iterrows():
        visible_col = (
            "REMAINING_SYMPTOMS"
            if "REMAINING_SYMPTOMS" in row.index
            else "CURRENT_SYMPTOMS"
        )

        remaining_symptoms = parse_list(row[visible_col])
        full_symptoms      = parse_list(row["FULL_SYMPTOMS"])
        conversation       = str(row["Conversation"])
        ground_truth       = str(row["PATHOLOGY"])

        # ── Run POMDP agent ───────────────────────────────
        result = task.run_benchmark_case(
            remaining_symptoms=remaining_symptoms,
            full_symptoms=full_symptoms,
            conversation=conversation,
            ground_truth=ground_truth,
            delta=DELTA,
            openai_client=client,
            model=MODEL,
            rephrase=REPHRASE_QUESTIONS,
            use_llm_proposal=USE_LLM_PROPOSAL,
            proposal_model=PROPOSAL_MODEL,
            alpha_risk=ALPHA_RISK,
            lambda_cost=LAMBDA_COST,
        )

        agent_state      = result["agent_state"]
        clarified_query  = result["clarified_query"]
        candidates_init  = result["candidates_init"]
        candidates_final = result["candidates_final"]
        family_name      = result.get("family_name") or ""

        state_counts[agent_state] = state_counts.get(agent_state, 0) + 1

        # ── Call LLM based on agent state ─────────────────
               
        raw_llm         = ""
        prediction_top1 = ""
        prediction_top5 = []
        llm_called      = False

        # Extra fields for ABSTAIN analysis
        # official_prediction is what we count in the paper.
        # llm_fallback_prediction is what the LLM would have answered,
        # but it is NOT counted as the official system prediction.
        official_prediction     = ""
        llm_fallback_prediction = ""
        llm_fallback_top5       = []

        if agent_state == "ANSWER":
            # In ANSWER state, the KG-POMDP controller has already made
             # the diagnostic decision. The LLM should not override it.
            prediction_top1 = result.get("top_candidate", "")
            prediction_top5 = candidate_names(candidates_final)[:5]
            raw_llm = ""
            llm_called = False
            official_prediction = prediction_top1

        elif agent_state == "PARTIAL":
            prompt = build_prompt_partial(
                conversation, clarified_query,
                candidates_final, candidates_init,
                family_name,
            )
            raw_llm, prediction_top1, prediction_top5 = call_llm(
                client, prompt
            )
            llm_called = True
            official_prediction = prediction_top1

        elif agent_state == "ABSTAIN":
            # Official system output remains ABSTAIN.
            # We still ask the LLM what it would have answered,
            # but only for safety/error analysis.
            prompt = build_prompt_abstain_fallback(
                conversation, clarified_query, candidates_init,
            )

            raw_llm, fallback_top1, fallback_top5 = call_llm(
                client, prompt
            )
            llm_called = True

            # Store the LLM fallback answer separately.
            llm_fallback_prediction = fallback_top1
            llm_fallback_top5       = fallback_top5

            # Keep official prediction as ABSTAIN.
            prediction_top1     = "ABSTAIN"
            prediction_top5     = []
            official_prediction = "ABSTAIN"

        else:
            # Safety fallback for unexpected states
            prompt = ""
            prediction_top1 = "ABSTAIN"
            prediction_top5 = []
            official_prediction = "ABSTAIN"

        # ── Save row ──────────────────────────────────────
        rows_out.append({
            "row_id":            i,
            "ground_truth":      ground_truth,
            "conversation":      conversation,
            "full_symptoms":     json.dumps(full_symptoms),
            "remaining_symptoms":json.dumps(remaining_symptoms),
            "resolved_initial_symptoms": json.dumps(
                result.get("resolved_initial_symptoms", [])
            ),

            # Agent state
            "agent_state":       agent_state,
            "family_name":       family_name,
            "max_belief":        result.get("max_belief", 0.0),

            # Hypothesis metrics
            "n_hypotheses_init": result["n_hypotheses_init"],
            "entropy_init":      result["entropy_init"],
            "candidates_init":   json.dumps(candidates_init),
            "n_hypotheses_final":result["n_hypotheses_final"],
            "entropy_final":     result["entropy_final"],
            "candidates_final":  json.dumps(candidates_final),

            # Clarification metrics
            "turns":             result["turns"],
            "stop_reason":       result["stop_reason"],
            "abstained":         result["abstained"],
            "question_log":      json.dumps(result["question_log"]),

            # Agentic proposal-verification metrics
            "use_llm_proposal": result.get("use_llm_proposal", False),
            "n_llm_proposals": result.get("n_llm_proposals", 0),
            "n_llm_approved": result.get("n_llm_approved", 0),
            "n_controller_overrides": result.get("n_controller_overrides", 0),
            "llm_proposal_acceptance_rate": result.get("llm_proposal_acceptance_rate"),
            "controller_override_rate": result.get("controller_override_rate"),
            "alpha_risk": result.get("alpha_risk", ALPHA_RISK),
            "lambda_cost": result.get("lambda_cost", LAMBDA_COST),

            # LLM output
            "clarified_query":          clarified_query,
            "top_candidate":            result.get("top_candidate", ""),
            "llm_called":               llm_called,
            "final_prompt":             prompt if llm_called else "",
            "raw_llm_output":           raw_llm,

            # Official prediction used for evaluation/reporting
            "prediction_top1":          prediction_top1,
            "prediction_top5":          json.dumps(prediction_top5),
            "official_prediction":      official_prediction,

            # LLM fallback answer for ABSTAIN cases only
            # This is stored for analysis but NOT counted as official prediction.
            "llm_fallback_prediction":  llm_fallback_prediction,
            "llm_fallback_top5":        json.dumps(llm_fallback_top5),
        })

        # ── Progress ──────────────────────────────────────
        print(f"\n{'='*70}")
        print(f"ROW {i+1}/{len(df)}")
        print(f"{'='*70}")
        print(f"GT              : {ground_truth}")
        print(f"Agent state     : {agent_state}")
        print(f"Family          : {family_name or 'N/A'}")
        print(f"Max belief      : {result.get('max_belief', 0.0):.4f}")
        print(f"Turns           : {result['turns']}")
        print(f"Stop reason     : {result['stop_reason']}")
        if USE_LLM_PROPOSAL:
            print(f"LLM proposals   : {result.get('n_llm_proposals', 0)}")
            print(f"Approved        : {result.get('n_llm_approved', 0)}")
            print(f"Overrides       : {result.get('n_controller_overrides', 0)}")
        print(f"Candidates final: {candidate_names(candidates_final)}")
        print(f"Prediction top1 : {prediction_top1}")
        print(f"State counts    : {state_counts}")

    # ── Save ──────────────────────────────────────────────
    out_df = pd.DataFrame(rows_out)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    # ── Final summary ─────────────────────────────────────
    total = len(out_df)
    print(f"\n{'='*70}")
    print(f"FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"Total cases      : {total}")
    print(f"ANSWER           : {state_counts.get('ANSWER', 0)} "
          f"({100*state_counts.get('ANSWER',0)/total:.1f}%)")
    print(f"PARTIAL          : {state_counts.get('PARTIAL', 0)} "
          f"({100*state_counts.get('PARTIAL',0)/total:.1f}%)")
    print(f"ABSTAIN          : {state_counts.get('ABSTAIN', 0)} "
          f"({100*state_counts.get('ABSTAIN',0)/total:.1f}%)")
    if USE_LLM_PROPOSAL:
        n_prop = int(out_df["n_llm_proposals"].sum()) if "n_llm_proposals" in out_df else 0
        n_app = int(out_df["n_llm_approved"].sum()) if "n_llm_approved" in out_df else 0
        n_ovr = int(out_df["n_controller_overrides"].sum()) if "n_controller_overrides" in out_df else 0
        print(f"LLM proposals    : {n_prop}")
        app_pct = 100*n_app/n_prop if n_prop else 0.0
        ovr_pct = 100*n_ovr/n_prop if n_prop else 0.0
        print(f"LLM approved     : {n_app} ({app_pct:.1f}%)")
        print(f"Overrides        : {n_ovr} ({ovr_pct:.1f}%)")
    print(f"\nSaved to: {OUT_CSV}")


if __name__ == "__main__":
    main()
