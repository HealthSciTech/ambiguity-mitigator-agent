"""Run final-model verification over diagnostic Agent output.

ANSWER  → LLM verifies POMDP top candidate (may confirm or revise)
PARTIAL → LLM ranks within family (same as before)
ABSTAIN → LLM gives counterfactual (stored as official_prediction,
          but flagged as abstain for metrics)

Every output records the provider, requested model ID, and the
provider-returned model ID when the API supplies one. Files are written
outside ``results/release_v1``.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

THIS    = Path(__file__).resolve()
OPENCHA_DIR = THIS.parents[2]
REPO_ROOT = THIS.parents[4]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

AGENT_CSV = (
    REPO_ROOT / "results" / "working" / "diagnostic_ambiguity"
    / "agentic_gpt5.csv"
)
MAP_CSV = (
    OPENCHA_DIR / "data" / "symptom_diagnosis"
    / "diagnosis_lookup_release_v1.csv"
)
OUT_DIR = REPO_ROOT / "results" / "working" / "diagnostic_ambiguity"

MAX_RETRIES = 3
RETRY_WAIT  = 30

MODELS = {
    "claude": {
        "display_name": "claude-opus-4.8",
        "provider":    "anthropic",
        "model_id":    os.getenv("CLAUDE_MODEL_ID", "claude-opus-4-8"),
        "api_key_env": "ANTHROPIC_API_KEY",
        "out_name":    "agentic_claude_opus_4_8_full.csv",
    },
    "gemini": {
        "display_name": "gemini-3.1-pro",
        "provider":    "openrouter",
        "model_id":    os.getenv(
            "GEMINI_MODEL_ID", "google/gemini-3.1-pro-preview"
        ),
        "api_key_env": "OPENROUTER_API_KEY",
        "out_name":    "agentic_gemini_3_1_pro_full.csv",
    },
    "llama": {
        "display_name": "llama-3.3-70b",
        "provider":    "openrouter",
        "model_id":    os.getenv(
            "LLAMA_MODEL_ID", "meta-llama/llama-3.3-70b-instruct"
        ),
        "api_key_env": "OPENROUTER_API_KEY",
        "out_name":    "agentic_llama_3_3_70b_full.csv",
    },
    "mistral": {
        "display_name": "mistral-large",
        "provider":    "mistral",
        "model_id":    os.getenv("MISTRAL_MODEL_ID", "mistral-large-2512"),
        "api_key_env": "MISTRAL_API_KEY",
        "out_name":    "agentic_mistral_large_full.csv",
    },
}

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

# ── Prompts ───────────────────────────────────────────────────────────────────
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

SYSTEM_ABSTAIN = """You are a board-certified physician.
The symbolic agent abstained — insufficient evidence to determine diagnosis safely.
This is counterfactual analysis. Give your best clinical judgment.
Choose ONLY from the candidate set provided.
Return ONLY valid JSON:
{"final_diagnosis": "exact candidate name", "prediction_top5": ["d1","d2","d3","d4","d5"], "reason": "one evidence-based sentence"}"""


# ── Provider callers ──────────────────────────────────────────────────────────

def call_openrouter(model_id, prompt):
    from openai import OpenAI
    import requests
    client = OpenAI(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1"
    )
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=300,
    )
    msg = resp.choices[0].message
    content = msg.content
    if not content:
        content = getattr(msg, "reasoning", "") or ""
    if not content:
        content = str(msg)
    return content or "", str(getattr(resp, "model", "") or "")

def call_anthropic(model_id, prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    msg = client.messages.create(
        model=model_id, max_tokens=300, temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return (
        msg.content[0].text if msg.content else "",
        str(getattr(msg, "model", "") or ""),
    )


def call_mistral(model_id, prompt):
    from mistralai import Mistral
    client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))
    resp = client.chat.complete(
        model=model_id, temperature=0.0, max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return (
        resp.choices[0].message.content or "",
        str(getattr(resp, "model", "") or ""),
    )


PROVIDER_FNS = {
    "openrouter": call_openrouter,
    "anthropic": call_anthropic,
    "mistral":   call_mistral,
}


def call_with_retry(provider, model_id, prompt):
    fn = PROVIDER_FNS[provider]
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            result = fn(model_id, prompt)
            time.sleep(10)  # rate limit buffer
            return result
        except Exception as e:
            last_err = e
            wait = RETRY_WAIT * (attempt + 1)
            print(f"    retry {attempt+1}/{MAX_RETRIES} in {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError(f"All retries failed: {last_err}")


def parse_list(x):
    import ast
    if not x or (isinstance(x, float)): return []
    try:
        r = json.loads(str(x))
        if isinstance(r, list): return r
    except: pass
    try:
        r = ast.literal_eval(str(x))
        if isinstance(r, list): return r
    except: pass
    return []


def parse_llm_response(raw, cands):
    s = re.sub(r"^```(?:json)?\s*", "", str(raw).strip())
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj  = json.loads(s)
        top1 = str(obj.get("final_diagnosis", "")).strip()
        top5 = [str(x) for x in obj.get("prediction_top5", [])][:5]
        if not top1: top1 = cands[0] if cands else ""
        return top1, top5
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj  = json.loads(m.group())
                top1 = str(obj.get("final_diagnosis", "")).strip()
                top5 = [str(x) for x in obj.get("prediction_top5", [])][:5]
                return top1 or (cands[0] if cands else ""), top5
            except Exception:
                pass
    return cands[0] if cands else "", cands[:5]


# ── Per-row inference — LLM called for ALL rows ───────────────────────────────

def run_one_row(row, provider, model_id):
    state    = str(row.get("agent_state", ""))
    system   = {
        "ANSWER":  SYSTEM_ANSWER,
        "PARTIAL": SYSTEM_PARTIAL,
        "ABSTAIN": SYSTEM_ABSTAIN,
    }.get(state, SYSTEM_PARTIAL)

    cands    = [c["name"] for c in parse_list(row.get("candidates_final", "[]"))]
    cand_str = ", ".join(cands[:8]) if cands else "none"
    u_text   = str(row.get("clarified_query", row.get("u_prime_text", "")))

    user = (
        f"{u_text}\n\n"
        f"POMDP top candidate: {row.get('top_candidate','')}\n"
        f"Clinical family: {row.get('family_name','')}\n"
        f"Candidate set (choose ONLY from these): {cand_str}"
    )

    prompt = f"{system}\n\n{user}"

    try:
        raw, returned_model_id = call_with_retry(provider, model_id, prompt)
        top1, top5 = parse_llm_response(raw, cands)
        # For ABSTAIN: record LLM prediction but mark state correctly
        return top1, top5, raw, state, returned_model_id
    except Exception as e:
        top = str(row.get("top_candidate", cands[0] if cands else ""))
        return top, cands[:5], f"ERROR: {e}", state, ""


# ── Per-model run ─────────────────────────────────────────────────────────────

def run_model(model_key, agent_df, n=None):
    cfg      = MODELS[model_key]
    provider = cfg["provider"]
    model_id = cfg["model_id"]

    if not os.getenv(cfg["api_key_env"]):
        print(f"SKIP {model_key}: {cfg['api_key_env']} not set")
        return

    df      = agent_df.head(n) if n else agent_df.copy()
    out_csv = OUT_DIR / cfg["out_name"]

    print(f"\n{'='*60}")
    print(f"Model: {model_key} ({model_id})")
    print(f"Rows:  {len(df)} (ALL states — LLM called for every row)")
    print(f"Out:   {out_csv.name}")
    print(f"{'='*60}")

    rows_out = []

    for i, (_, row) in enumerate(df.iterrows()):
        gt    = str(row.get("ground_truth", ""))
        state = str(row.get("agent_state", ""))

        try:
            official, top5, raw, _, returned_model_id = run_one_row(
                row.to_dict(), provider, model_id
            )
        except Exception as e:
            official = str(row.get("top_candidate", ""))
            top5     = []
            raw      = f"ERROR: {e}"
            returned_model_id = ""

        # Official prediction for metrics:
        # ABSTAIN stays as ABSTAIN for evaluation purposes
        # but we also record what the LLM said
        official_for_metrics = "ABSTAIN" if state == "ABSTAIN" else official
        llm_prediction       = official  # what the LLM actually said

        exact   = official_for_metrics.strip().lower() == gt.strip().lower()
        cat_cor = cat_ok(official_for_metrics, gt)
        icd_cor = get_icd(official_for_metrics) == get_icd(gt) and get_icd(gt) != "?"

        out = row.to_dict()
        out.update({
            "official_prediction":    official_for_metrics,
            "llm_prediction_raw":     llm_prediction,
            "prediction_top5":        json.dumps(top5),
            "pred_category":          get_cat(official_for_metrics),
            "pred_icd10":             get_icd(official_for_metrics),
            "exact_match":            exact,
            "category_match":         cat_cor,
            "icd_match":              icd_cor,
            "raw_llm_output":         raw,
            "final_model":            cfg["display_name"],
            "provider":               provider,
            "requested_model_id":     model_id,
            "provider_returned_model_id": returned_model_id,
            "algorithm_version":      (
                "diagnostic-final-sweep-release-v1-compat-2026-07"
            ),
        })
        rows_out.append(out)

        gt_str   = gt[:35]
        pred_str = official_for_metrics[:35]
        e_mark   = "✓" if exact else "✗"
        c_mark   = "✓" if cat_cor else "✗"
        print(f"  [{i+1:4d}/{len(df)}] {state:8s} exact{e_mark} cat{c_mark} "
              f"| GT: {gt_str:<35} | Pred: {pred_str}")

        if (i + 1) % 50 == 0:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows_out).to_csv(out_csv, index=False)
            print(f"  [checkpoint: {i+1} rows saved]")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(rows_out)
    result_df.to_csv(out_csv, index=False)

    n_total  = len(result_df)
    exact    = int(result_df["exact_match"].sum())
    cat_corr = int(result_df["category_match"].sum())
    icd_corr = int(result_df["icd_match"].sum())
    states   = {s: int((result_df["agent_state"]==s).sum())
                for s in ["ANSWER","PARTIAL","ABSTAIN"]}

    print(f"\n{'='*60}")
    print(f"DONE: {model_key}")
    print(f"{'='*60}")
    print(f"States:         {states}")
    print(f"Exact match:    {exact}/{n_total} ({100*exact/n_total:.2f}%)")
    print(f"Category match: {cat_corr}/{n_total} ({100*cat_corr/n_total:.2f}%)")
    print(f"ICD match:      {icd_corr}/{n_total} ({100*icd_corr/n_total:.2f}%)")
    print(f"Saved: {out_csv}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=list(MODELS.keys()))
    group.add_argument("--all",   action="store_true",
                       help="Run all models sequentially")
    parser.add_argument("--n", type=int, default=None,
                        help="Limit to first N rows (debug)")
    args = parser.parse_args()

    if not AGENT_CSV.exists():
        raise FileNotFoundError(
            f"Agent results not found: {AGENT_CSV}\n"
            f"Run the gpt-5.5 full run first."
        )

    agent_df = pd.read_csv(AGENT_CSV)
    print(f"Loaded: {len(agent_df)} rows from {AGENT_CSV.name}")
    print(f"States: {agent_df['agent_state'].value_counts().to_dict()}")

    models_to_run = list(MODELS.keys()) if args.all else [args.model]

    available = []
    for mk in models_to_run:
        if os.getenv(MODELS[mk]["api_key_env"]):
            available.append(mk)
        else:
            print(f"SKIP {mk}: {MODELS[mk]['api_key_env']} not set")

    if not available:
        print("No models available — set API key environment variables")
        return

    print(f"\nRunning sequentially: {available}")
    print("LLM called for ALL 1034 rows per model\n")

    for mk in available:
        run_model(mk, agent_df, args.n)

    print("\nAll done. Use openCHA/experiments/evaluate_release.py for "
          "standardized release metrics.")


if __name__ == "__main__":
    main()
