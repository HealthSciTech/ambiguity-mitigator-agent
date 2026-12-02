"""Run the release-v1-compatible diagnostic ambiguity agent.

Hidden full symptoms are used only as a simulated benchmark-answer oracle.
They are never passed to the final diagnostic model as ground-truth labels.
Outputs are written outside the frozen ``results/release_v1`` directory.
"""
import argparse
import csv, json, os, re, sys
from pathlib import Path
import pandas as pd

# Path fix — file is at src/openCHA/experiments/diagnostic_ambiguity/
THIS  = Path(__file__).resolve()
OPENCHA_DIR = THIS.parents[2]
REPO_ROOT = THIS.parents[4]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from openCHA.llms import initialize_llm, LLMType
from openCHA.tasks.ambiguity.diagnostic_ambiguity_task import DiagnosticAmbiguityTask
from openCHA.tasks.ambiguity.agentic_ambiguity_controller import AgenticAmbiguityController

# ── Config ────────────────────────────────────────────────────────────────────
TEST_CSV = (
    OPENCHA_DIR / "data" / "symptom_diagnosis"
    / "test_patient_dx_symptoms.csv"
)
OUT_CSV = (
    REPO_ROOT / "results" / "working" / "diagnostic_ambiguity"
    / "agentic_gpt5.csv"
)
MAP_CSV = (
    OPENCHA_DIR / "data" / "symptom_diagnosis"
    / "diagnosis_lookup_release_v1.csv"
)

INNER_MODEL = os.getenv("SYMPTOM_RESOLVER_MODEL", "gpt-5.5")
FINAL_MODEL = os.getenv("GPT5_MODEL_ID", "gpt-5.5")
# ── Category + ICD-10 map ─────────────────────────────────────────────────────
CAT_MAP, ICD_MAP = {}, {}
if MAP_CSV.exists():
    with MAP_CSV.open(newline="", encoding="utf-8") as _handle:
        for _r in csv.DictReader(_handle):
            k = _r["diagnosis_name"].strip().lower()
            CAT_MAP[k] = _r.get("category", "").strip()
            ICD_MAP[k] = _r.get("icd10", "").strip()

def get_cat(n): return CAT_MAP.get(str(n).strip().lower(), "?")
def get_icd(n): return ICD_MAP.get(str(n).strip().lower(), "?")
def cat_ok(pred, gt):
    gc = get_cat(gt)
    return gc != "?" and get_cat(pred).lower() == gc.lower()

# ── Final LLM prompts ─────────────────────────────────────────────────────────
SYSTEM_ANSWER = """You are a board-certified physician acting as a diagnostic verifier.
The symbolic POMDP agent selected one diagnosis with high confidence.
Verify it is clinically plausible given the evidence summary.
If plausible: confirm it.
If NOT plausible: choose the best alternative from the candidate set ONLY.
If the top candidate is in the candidate set and matches the evidence, always confirm it.
Return ONLY valid JSON:
{"final_diagnosis": "exact candidate name", "decision": "confirmed", "prediction_top5": ["d1","d2","d3","d4","d5"], "reason": "one evidence-based sentence"}"""

SYSTEM_PARTIAL = """You are a board-certified physician acting as a diagnostic ranker.
The symbolic agent identified a clinical family but cannot distinguish between candidates.
Rank the candidates using the confirmed and denied evidence in the summary above.

Rules:
- Choose ONLY from the candidate set provided
- Use confirmed and denied symptoms as your primary evidence
- Use population prevalence ONLY as a tiebreaker when symptoms do not distinguish
- Viral sinusitis is more common than bacterial UNLESS: purulent nasal discharge confirmed, symptoms lasting >7 days, severe focal facial pain, or double-worsening pattern present
- When diarrhea OR productive cough with mucus/sputum OR wheezing are confirmed, prefer lower respiratory diagnoses (acute bronchitis, childhood asthma) over upper respiratory ones
- When symptoms are limited to throat, tonsils, or mild nasal symptoms only, prefer upper respiratory diagnoses (pharyngitis, sinusitis)

Return ONLY valid JSON:
{"final_diagnosis": "exact candidate name", "prediction_top5": ["d1","d2","d3","d4","d5"], "reason": "one evidence-based sentence"}"""

SYSTEM_ABSTAIN = """Counterfactual analysis only — NOT counted in official metrics.
Return ONLY valid JSON:
{"final_diagnosis": "best guess from candidates", "prediction_top5": ["d1","d2","d3","d4","d5"], "reason": "one sentence"}"""


def call_final_llm(client, result):
    state    = result["agent_state"]
    system   = {"ANSWER": SYSTEM_ANSWER, "PARTIAL": SYSTEM_PARTIAL}.get(state, SYSTEM_ABSTAIN)
    cands    = [c["name"] for c in result.get("candidates_final", [])]
    cand_str = ", ".join(cands[:8]) if cands else "none"
    u_text   = result.get("u_prime_text", result.get("clarified_query", ""))

    user = (
        f"{u_text}\n\n"
        f"POMDP top candidate: {result.get('top_candidate','')}\n"
        f"Clinical family: {result.get('family_name','')}\n"
        f"Candidate set (choose ONLY from these): {cand_str}"
    )

    raw = ""
    try:
        resp = client.responses.create(
            model=FINAL_MODEL,
            input=f"{system}\n\n{user}",
            max_output_tokens=300,
        )
        raw = getattr(resp, "output_text", "") or ""
    except Exception:
        try:
            resp = client.chat.completions.create(
                model=FINAL_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=0.0, max_tokens=300,
            )
            raw = resp.choices[0].message.content or ""
        except Exception as e:
            top = result.get("top_candidate", cands[0] if cands else "")
            return top, cands[:5], str(e)

    # Parse JSON
    s = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj  = json.loads(s)
        top1 = str(obj.get("final_diagnosis", "")).strip()
        top5 = [str(x) for x in obj.get("prediction_top5", [])][:5]
        if not top1:
            top1 = cands[0] if cands else ""
        return top1, top5, raw
    except Exception:
        # Find JSON anywhere in text
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj  = json.loads(m.group())
                top1 = str(obj.get("final_diagnosis", "")).strip()
                top5 = [str(x) for x in obj.get("prediction_top5", [])][:5]
                return top1 or (cands[0] if cands else ""), top5, raw
            except Exception:
                pass
        # Last resort: POMDP top candidate
        top = result.get("top_candidate", cands[0] if cands else "")
        return top, cands[:5], raw


def parse_list(x):
    import ast
    if not x or isinstance(x, float): return []
    try:
        r = json.loads(str(x))
        if isinstance(r, list): return r
    except: pass
    try:
        r = ast.literal_eval(str(x))
        if isinstance(r, list): return r
    except: pass
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n", type=int, default=None, help="Use only the first N rows."
    )
    parser.add_argument("--output", type=Path, default=OUT_CSV)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate inputs and configuration without contacting Neo4j "
            "or a model API."
        ),
    )
    args = parser.parse_args()

    if args.n is not None and args.n < 1:
        parser.error("--n must be at least 1")
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Diagnostic test data not found: {TEST_CSV}")
    if not MAP_CSV.is_file():
        raise FileNotFoundError(f"Diagnosis lookup not found: {MAP_CSV}")

    df = pd.read_csv(TEST_CSV)
    required_columns = {"PATHOLOGY", "FULL_SYMPTOMS"}
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(
            f"Diagnostic test data is missing columns: {missing_columns}"
        )
    if args.n is not None:
        df = df.head(args.n)

    if args.dry_run:
        print("Diagnostic ambiguity run plan")
        print(f"  Rows: {len(df)}")
        print(f"  Test data: {TEST_CSV}")
        print(f"  Diagnosis lookup: {MAP_CSV} ({len(CAT_MAP)} entries)")
        print(f"  Inner model: {INNER_MODEL}")
        print(f"  Final model: {FINAL_MODEL}")
        print(f"  Output: {args.output}")
        print(
            "  OPENAI_API_KEY: "
            + ("set" if os.getenv("OPENAI_API_KEY") else "not set")
        )
        print(
            "  NEO4J_PASSWORD: "
            + ("set" if os.getenv("NEO4J_PASSWORD") else "not set")
        )
        print("Dry run complete: no API or Neo4j connection was made.")
        return

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key: raise RuntimeError("OPENAI_API_KEY not set")
    neo4j_password = os.getenv("NEO4J_PASSWORD")
    if not neo4j_password:
        raise RuntimeError("NEO4J_PASSWORD not set")

    from openai import OpenAI

    openai_client = OpenAI(api_key=api_key)
    inner_llm     = initialize_llm(llm=LLMType.OPENAI, openai_api_key=api_key)
    task          = DiagnosticAmbiguityTask(
        password=neo4j_password,
        llm_client=openai_client,
        resolver_model=INNER_MODEL,
    )
    agent = AgenticAmbiguityController(
        task=task,
        inner_llm=inner_llm,
        model=INNER_MODEL,
        max_turns=5,
        legacy_multi_interpretation=True,
        legacy_expansion_as_present=True,
    )

    print(f"Loaded {len(df)} rows | Inner: {INNER_MODEL} | Final: {FINAL_MODEL}")
    print(f"Category map: {len(CAT_MAP)} entries")

    rows_out = []

    for i, (_, row) in enumerate(df.iterrows()):
        gt = str(row.get("PATHOLOGY", row.get("ground_truth", "")))

        if "REMAINING_SYMPTOMS" in row.index:
            remaining = parse_list(row["REMAINING_SYMPTOMS"])
        elif "CURRENT_SYMPTOMS" in row.index:
            remaining = parse_list(row["CURRENT_SYMPTOMS"])
        else:
            remaining = [str(row.get("symptoms", ""))]

        full = parse_list(row.get("FULL_SYMPTOMS", "")) or remaining
        conversation = str(row.get("Conversation", row.get("conversation",
            f"Patient presents with: {', '.join(remaining)}")))

        print(f"\n{'='*65}")
        print(f"ROW {i+1}/{len(df)}")
        print(f"{'='*65}")
        print(f"GT:          {gt} | cat={get_cat(gt)} | ICD={get_icd(gt)}")
        print(f"Symptoms:    {remaining[:5]}")

        try:
            result = agent.run(
                remaining_symptoms=remaining,
                full_symptoms=full,
                conversation=conversation,
                ground_truth=gt,
                rephrase=True,
            )
        except Exception as e:
            print(f"Agent ERROR: {e}")
            result = {
                "agent_state": "ABSTAIN", "clarified_query": conversation,
                "u_prime": {}, "u_prime_text": conversation,
                "ambiguity_report": {}, "expansion_done": False,
                "top_candidate": "", "family_name": "", "max_belief": 0.0,
                "turns": 0, "stop_reason": "error", "question_log": [],
                "candidates_final": [], "candidates_init": [],
                "n_hypotheses_init": 0, "n_hypotheses_final": 0,
                "entropy_init": 0.0, "entropy_final": 0.0,
            }

        state = result["agent_state"]
        ar    = result.get("ambiguity_report", {})

        print(f"\nPHASE 1A — Ambiguity:")
        print(f"  Types:   {ar.get('ambiguity_types',[])}")
        print(f"  Summary: {ar.get('summary','')[:100]}")

        print(f"\nPHASE 1B/1C — Hypothesis Space:")
        print(f"  H(0)={result['n_hypotheses_init']} H(f)={result['n_hypotheses_final']} "
              f"Expansion={result.get('expansion_done',False)}")
        print(f"  Entropy: {result['entropy_init']:.3f} → {result['entropy_final']:.3f} bits")

        print(f"\nPHASE 2 — POMDP:")
        print(f"  State={state} Turns={result['turns']} "
              f"MaxB={result['max_belief']:.4f} Stop={result['stop_reason']}")
        print(f"  Top: {result['top_candidate']} | Family: {result.get('family_name','')}")
        for q in result.get("question_log", []):
            ans = "YES" if q.get("present") else "NO"
            print(f"  Q: {q.get('question',q.get('name',''))[:60]} → {ans} (IG={q.get('ig',0):.4f})")

        print(f"\nPHASE 3 — Evidence u':")
        u = result.get("u_prime", {})
        for k in ["presentation","confirmed_evidence","ruled_out","remaining_uncertainty","clinical_question"]:
            v = str(u.get(k, "")).strip()
            if v: print(f"  {k}: {v[:90]}")

        # Phase 4
        if state == "ABSTAIN":
            official, pred_top1, pred_top5, raw_llm = "ABSTAIN", "ABSTAIN", [], ""
            fallback, ft5, _ = call_final_llm(openai_client, result)
        else:
            pred_top1, pred_top5, raw_llm = call_final_llm(openai_client, result)
            if not pred_top1:
                pred_top1 = result.get("top_candidate", "")
            official, fallback, ft5 = pred_top1, "", []

        exact   = official.strip().lower() == gt.strip().lower()
        cat_cor = cat_ok(official, gt)
        icd_cor = get_icd(official) == get_icd(gt) and get_icd(gt) != "?"

        print(f"\nPHASE 4 — Prediction:")
        print(f"  GT:     {gt} | cat={get_cat(gt)} | ICD={get_icd(gt)}")
        print(f"  Top-1:  {official} | cat={get_cat(official)} | ICD={get_icd(official)}")
        print(f"  Exact={exact} Cat={cat_cor} ICD={icd_cor}")
        print(f"  Top-5:")
        for p in pred_top5:
            e = "✓" if p.strip().lower()==gt.strip().lower() else "✗"
            c = "✓" if cat_ok(p, gt) else "✗"
            print(f"    exact{e} cat{c}  {p} | {get_cat(p)} | {get_icd(p)}")

        rows_out.append({
            "row_id":                i,
            "ground_truth":          gt,
            "gt_category":           get_cat(gt),
            "gt_icd10":              get_icd(gt),
            "conversation":          conversation,
            "agent_state":           state,
            "family_name":           result.get("family_name", ""),
            "max_belief":            result["max_belief"],
            "turns":                 result["turns"],
            "stop_reason":           result["stop_reason"],
            "top_candidate":         result["top_candidate"],
            "n_hypotheses_init":     result["n_hypotheses_init"],
            "n_hypotheses_final":    result["n_hypotheses_final"],
            "entropy_init":          result["entropy_init"],
            "entropy_final":         result["entropy_final"],
            "ambiguity_summary":     ar.get("summary", ""),
            "ambiguity_types":       json.dumps(ar.get("ambiguity_types", [])),
            "expansion_done":        result.get("expansion_done", False),
            "candidates_init":       json.dumps(result.get("candidates_init", [])),
            "candidates_final":      json.dumps(result.get("candidates_final", [])),
            "question_log":          json.dumps(result.get("question_log", [])),
            "u_prime":               json.dumps(result.get("u_prime", {})),
            "clarified_query":       result.get("clarified_query", ""),
            "prediction_top1":       pred_top1,
            "prediction_top5":       json.dumps(pred_top5),
            "official_prediction":   official,
            "pred_category":         get_cat(official),
            "pred_icd10":            get_icd(official),
            "exact_match":           exact,
            "category_match":        cat_cor,
            "icd_match":             icd_cor,
            "llm_fallback_prediction": fallback,
            "llm_fallback_top5":     json.dumps(ft5),
            "raw_llm_output":        raw_llm,
            "inner_model":           INNER_MODEL,
            "final_model":           FINAL_MODEL,
        })

        # Save every 50 rows
        if (i + 1) % 50 == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows_out).to_csv(args.output, index=False)
            print(f"  [saved {i+1} rows]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(args.output, index=False)
    task.close()

    print(f"\n{'='*65}")
    print("SUMMARY")
    print(f"{'='*65}")
    n        = len(rows_out)
    states   = {s: sum(1 for r in rows_out if r["agent_state"]==s)
                for s in ["ANSWER","PARTIAL","ABSTAIN"]}
    exact    = sum(1 for r in rows_out if r["exact_match"] and r["official_prediction"]!="ABSTAIN")
    cat_corr = sum(1 for r in rows_out if r["category_match"] and r["official_prediction"]!="ABSTAIN")
    icd_corr = sum(1 for r in rows_out if r["icd_match"] and r["official_prediction"]!="ABSTAIN")
    print(f"States:         {states}")
    print(f"Exact match:    {exact}/{n} ({100*exact/n:.1f}%)")
    print(f"Category match: {cat_corr}/{n} ({100*cat_corr/n:.1f}%)")
    print(f"ICD match:      {icd_corr}/{n} ({100*icd_corr/n:.1f}%)")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
