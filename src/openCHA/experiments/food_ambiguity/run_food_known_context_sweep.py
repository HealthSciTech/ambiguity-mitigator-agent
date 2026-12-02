"""Run the known-context food-safety KG experiment.

This driver does not run a clarification POMDP: the dataset supplies the
patient condition. Stage A retrieves condition-specific KG evidence; Stage B
asks a final model to verify or resolve the symbolic state. Consequently,
clarification turns and entropy reduction are not applicable.

The default Stage A input is the hash-verified release artifact. New live
outputs are written outside ``results/release_v1`` so publication artifacts
cannot be overwritten accidentally.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

THIS    = Path(__file__).resolve()
OPENCHA_DIR = THIS.parents[2]
REPO_ROOT = THIS.parents[4]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from openCHA.tasks.ambiguity.food_ambiguity_task import FoodAmbiguityTask

DATA_CSV = OPENCHA_DIR / "data" / "food_safety" / "food_ambiguity_dataset.csv"
OUT_DIR = REPO_ROOT / "results" / "working" / "food_known_context"
BASE_OUT_CSV = OUT_DIR / "food_known_context_base.csv"
RETAINED_STAGE_A_CSV = (
    REPO_ROOT / "results" / "release_v1" / "food_safety_task"
    / "provenance" / "stage_a_known_context.csv"
)

DELTA   = 0.05
ALGORITHM_VERSION = "known-context-v3-property-evidence"
RUNNER_VERSION = "food-final-sweep-v2-2026-07"
PROMPT_VERSION = "food-known-context-final-v3"
EXPECTED_RELEASE_STAGE_A_SHA256 = (
    "4ec8d24baac20d8d541c7ec097d8c67dd8d721467717b5eb75eaee73c07d44ca"
)
INNER_MODEL = "gpt-5.5"   # used inside Stage A for question rephrasing —
                          # fixed for every run, mirrors AgenticAmbiguityController's
                          # INNER_MODEL on the diagnostic side. Separate from the
                          # swappable MODELS below, which is Stage B only.

# Defaults reproduce the named comparison families. Environment variables
# allow a retired alias to be replaced while preserving the exact requested
# and provider-returned identifiers in every output row and run manifest.
MODELS = {
    "gpt5": {
        "model_env": "GPT5_MODEL_ID",
        "default_model_id": "gpt-5.5",
        "provider": "openai",
        "out": "gpt-5.5__known_context.csv",
    },
    "claude": {
        "model_env": "CLAUDE_MODEL_ID",
        "default_model_id": "claude-opus-4-8",
        "provider": "anthropic",
        "out": "claude-opus-4.8__known_context.csv",
    },
    "gemini": {
        "model_env": "GEMINI_MODEL_ID",
        "default_model_id": "google/gemini-3.1-pro-preview",
        "provider": "openrouter",
        "out": "gemini-3.1-pro__known_context.csv",
    },
    "llama": {
        "model_env": "LLAMA_MODEL_ID",
        "default_model_id": "meta-llama/llama-3.3-70b-instruct",
        "provider": "openrouter",
        "out": "llama-3.3-70b__known_context.csv",
    },
    "mistral": {
        "model_env": "MISTRAL_MODEL_ID",
        "default_model_id": "mistral-large-2512",
        "provider": "mistral",
        "out": "mistral-large__known_context.csv",
    },
}

MAX_TOKENS_FIRST_TRY = 1600
MAX_TOKENS_RETRY     = 2400
REQUIRED_STAGE_A_COLUMNS = {
    "algorithm_version", "row_id", "ambiguous_query", "patient_context",
    "ground_truth", "symbolic_decision", "agent_state", "clarified_query",
    "risky_evidence", "safe_evidence", "food_properties",
    "confirmed_condition", "family_name", "clarification_question",
}


def get_client(provider: str):
    if provider == "openai":
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key: raise RuntimeError("OPENAI_API_KEY not set")
        return OpenAI(api_key=api_key)
    if provider == "mistral":
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key: raise RuntimeError("MISTRAL_API_KEY not set")
        from mistralai import Mistral
        return Mistral(api_key=api_key)
    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key: raise RuntimeError("ANTHROPIC_API_KEY not set")
        import anthropic
        return anthropic.Anthropic(api_key=api_key)
    # default: openrouter
    from openai import OpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key: raise RuntimeError("OPENROUTER_API_KEY not set")
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")


# ── Phase 4 prompts — keyed on agent_state (ANSWER/PARTIAL/ABSTAIN), ──────
# mirroring the diagnostic runner's ANSWER/PARTIAL/ABSTAIN handling, not
# food_agentic_controller.py's RISKY/SAFE/UNCERTAIN + override-list design.
# The symbolic decision (decision field) is authoritative; ANSWER asks the
# LLM to verify plausibility, not to re-derive the decision from scratch.

SYSTEM_ANSWER = """You are a clinical dietitian verifying a food-safety decision.
The patient's condition is known. The symbolic layer found condition-specific
RISKY or SAFE evidence for the extracted food terms, or identified that the
patient has no dietary restrictions.

CRITICAL: Distinguish absolute contraindications from conditional/moderation risks.
The KG flags many foods as "RISKY" even when they are safe in typical portions.

ABSOLUTE risks — always not_okay:
- Raw fish / undercooked meat → pregnancy
- Alcohol → pregnancy, liver disease
- ContainsGluten (regular wheat bread/pasta/crackers) → celiac disease
- ContainsLactose (regular dairy) → lactose intolerance
- HighSodium processed food (instant noodles, chips, bacon) → kidney disease or hypertension
- HighCaffeine/stimulant energy drinks → hypertension, arrhythmia, pregnancy,
  kidney disease, or GERD/acid reflux when the KG evidence matches
- Acidic, Spicy, Caffeinated, or Carbonated foods/drinks → GERD/acid reflux
  when the property applies to the food as described
- HighSugar drinks and desserts → diabetes/prediabetes

Moderation rules — lean okay unless the food is an extreme example:
- White rice, oatmeal, banana, whole-grain bread → okay for type 1 / type 2 diabetes
  (high-glycemic but not contraindicated when eaten in controlled portions)
- White rice with protein/vegetables (e.g. chicken curry) → okay for diabetes
- Natural fruit (banana, apple, mango, berries) → okay for diabetes
- Oatmeal, banana smoothie → okay for diabetes (not prediabetes — stricter there)
- Salmon, garlic bread, veggie burger, soy latte, protein bar → okay in moderation
- Kale/spinach → okay for hypothyroidism/hyperthyroidism
- Cauliflower pizza, gluten-free pizza, black bean burrito → okay for celiac/gluten intolerance

Use the supplied property-level KG evidence. If a strong property directly
matches the known condition, return not_okay unless the query explicitly
contains a modifier that negates it (for example gluten-free or low-sodium).
Do not treat a generic category match as proof when the specific food wording
contradicts it. Otherwise use the moderation rules above.

Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one evidence-based sentence"}"""

SYSTEM_PARTIAL = """You are a clinical dietitian acting as a food-safety judge.
The patient condition is known, but the knowledge graph returned conflicting
risky and safe evidence for the extracted food terms. Resolve the conflict
using the exact food wording, ingredients, preparation, and patient condition.

Apply the same moderation logic as for confirmed cases: only say not_okay for
absolute contraindications (raw fish → pregnancy, gluten → celiac, alcohol →
liver disease, high-sodium processed food → kidney/hypertension). Otherwise
lean okay.

Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one evidence-based sentence"}"""

SYSTEM_ABSTAIN = """You are a clinical dietitian. The patient condition is
known, but the knowledge graph found no condition-specific evidence or could
not identify the food reliably. Produce the required binary benchmark guess
using the exact query and general clinical nutrition knowledge. Use low
confidence when essential ingredient or preparation information is missing.
Only say not_okay for clear-cut contraindications. Otherwise okay.
Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence"}"""

USER_PROMPT_TEMPLATE = """{clarified_query}

Internal agent state: {agent_state}
Symbolic decision: {symbolic_decision}
Confirmed condition: {confirmed_condition}
Clinical family: {family_name}
Risky KG evidence: {risky_evidence}
Safe KG evidence: {safe_evidence}
Food properties: {food_properties}
Missing-information question: {clarification_question}"""


def _select_system(agent_state: str) -> str:
    return {"ANSWER": SYSTEM_ANSWER, "PARTIAL": SYSTEM_PARTIAL}.get(agent_state, SYSTEM_ABSTAIN)


def _final_user_prompt(row: pd.Series) -> str:
    def present(value: object, fallback: str) -> str:
        if pd.isna(value) or not str(value).strip():
            return fallback
        return str(value)

    return USER_PROMPT_TEMPLATE.format(
        clarified_query=present(row.get("clarified_query"), ""),
        agent_state=present(row.get("agent_state"), "ABSTAIN"),
        symbolic_decision=present(row.get("symbolic_decision"), "ABSTAIN"),
        confirmed_condition=present(row.get("confirmed_condition"), "none"),
        family_name=present(row.get("family_name"), "none"),
        risky_evidence=present(row.get("risky_evidence"), "[]"),
        safe_evidence=present(row.get("safe_evidence"), "[]"),
        food_properties=present(row.get("food_properties"), "[]"),
        clarification_question=present(
            row.get("clarification_question"), "none"
        ),
    )


def call_llm(client, model_id, provider, system, user, max_tokens):
    """Return ``(text, provider_returned_model_id)`` after bounded retries."""
    for attempt in range(3):
        try:
            if provider == "anthropic":
                resp = client.messages.create(
                    model=model_id, max_tokens=max_tokens, system=system,
                    messages=[{"role": "user", "content": user}],
                )
                raw = resp.content[0].text if resp.content else ""
                time.sleep(0.3)
                return raw, str(getattr(resp, "model", "") or "")
            elif provider == "mistral":
                resp = client.chat.complete(
                    model=model_id, max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                )
                return (
                    resp.choices[0].message.content or "",
                    str(getattr(resp, "model", "") or ""),
                )
            elif provider == "openai":
                # GPT-5.5 needs the responses API first — chat.completions
                # alone produced used_fallback=10/10 on a first smoke test
                # (empty/unparseable content), matching what
                # the diagnostic runner already found on the diagnostic side.
                try:
                    resp = client.responses.create(
                        model=model_id,
                        input=f"{system}\n\n{user}",
                        max_output_tokens=max_tokens,
                    )
                    raw = getattr(resp, "output_text", "") or ""
                    if raw.strip():
                        return raw, str(getattr(resp, "model", "") or "")
                except Exception:
                    pass
                resp = client.chat.completions.create(
                    model=model_id, max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                )
                return (
                    resp.choices[0].message.content or "",
                    str(getattr(resp, "model", "") or ""),
                )
            else:
                # openrouter — shared chat.completions shape
                resp = client.chat.completions.create(
                    model=model_id, max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                )
                return (
                    resp.choices[0].message.content or "",
                    str(getattr(resp, "model", "") or ""),
                )
        except Exception as e:
            if attempt == 2:
                return f"ERROR: {type(e).__name__}: {e}", ""
            time.sleep(1.0)
    return "", ""


def _parse_decision(raw: str, fallback: str) -> tuple:
    """Returns decision, confidence, reasoning, used_fallback, raw_text."""
    s = re.sub(r"^```(?:json)?\s*", "", (raw or "").strip())
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        dec = str(obj.get("decision", "")).strip().lower()
        if dec in ("okay", "not_okay"):
            confidence = str(obj.get("confidence", "low")).strip().lower()
            if confidence not in ("high", "medium", "low"):
                confidence = "low"
            reasoning = str(obj.get("reasoning", "")).strip()
            return dec, confidence, reasoning, False, raw
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group())
                dec = str(obj.get("decision", "")).strip().lower()
                if dec in ("okay", "not_okay"):
                    confidence = str(obj.get("confidence", "low")).strip().lower()
                    if confidence not in ("high", "medium", "low"):
                        confidence = "low"
                    reasoning = str(obj.get("reasoning", "")).strip()
                    return dec, confidence, reasoning, False, raw
            except Exception:
                pass
    return fallback, "low", "Fallback used after an invalid model response.", True, raw


def run_known_context_stage(
    df: pd.DataFrame, source_sha256: str
) -> pd.DataFrame:
    """Stage A: retrieve KG evidence for the already-known condition."""
    neo4j_password = os.getenv("NEO4J_PASSWORD")
    api_key = os.getenv("OPENAI_API_KEY")
    if not neo4j_password:
        raise RuntimeError("NEO4J_PASSWORD not set")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    from openai import OpenAI

    task = FoodAmbiguityTask(password=neo4j_password)
    inner_client = OpenAI(api_key=api_key)
    rows_out = []

    for i, (_, row) in enumerate(df.iterrows()):
        ambig   = str(row["ambiguous_query"])
        context = str(row["patient_context"])
        query   = str(row["query"])
        gt      = str(row["decision"]).strip().lower()

        print(f"[{i+1}/{len(df)}] {ambig[:60]!r} | context={context}")

        result = task.run_known_context_case(
            food_query=ambig,
            patient_context=context,
            ground_truth=gt,
            openai_client=inner_client,
            model=INNER_MODEL,
        )

        rows_out.append({
            "algorithm_version":    ALGORITHM_VERSION,
            "source_sha256":        source_sha256,
            "row_id":              i,
            "ambiguous_query":     ambig,
            "patient_context":     context,
            "query":               query,
            "ground_truth":        gt,
            "food_phrase":         result["food_phrase"],
            "symbolic_decision":   result["decision"],
            "agent_state":         result["agent_state"],
            "family_name":         result.get("family_name", ""),
            "max_belief":          result["max_belief"],
            "n_hypotheses_init":   result["n_hypotheses_init"],
            "n_hypotheses_final":  result["n_hypotheses_final"],
            "entropy_init":        result["entropy_init"],
            "entropy_final":       result["entropy_final"],
            "turns":               result["turns"],
            "stop_reason":         result["stop_reason"],
            "question_log":        json.dumps(result["question_log"]),
            "risky_evidence":       json.dumps(result.get("risky_evidence", [])),
            "safe_evidence":        json.dumps(result.get("safe_evidence", [])),
            "food_properties":      json.dumps(result.get("food_properties", [])),
            "needs_clarification":  result.get("needs_clarification", False),
            "clarification_question": result.get("clarification_question") or "",
            "candidates_init":     json.dumps(result["candidates_init"]),
            "candidates_final":    json.dumps(result["candidates_final"]),
            "confirmed_condition": result.get("confirmed_condition") or "",
            "ground_truth_cid":    result.get("ground_truth_cid") or "",
            "clarified_query":     result["clarified_query"],
        })

        if (i + 1) % 50 == 0:
            BASE_OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows_out).to_csv(BASE_OUT_CSV, index=False)
            print(f"  [checkpoint: {i+1} rows]")

    BASE_OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    base_df = pd.DataFrame(rows_out)
    base_df.to_csv(BASE_OUT_CSV, index=False)
    print(f"Stage A done. Saved: {BASE_OUT_CSV}")

    states = base_df["agent_state"].value_counts().to_dict()
    print(f"Agent states: {states}")
    print("Clarification turns: not applicable (known-context experiment)")
    print("Entropy reduction: not applicable (known-context experiment)")
    task.close()
    return base_df


def _resolved_model_config(model_key: str) -> dict:
    cfg = dict(MODELS[model_key])
    model_id = os.getenv(cfg["model_env"], cfg["default_model_id"]).strip()
    if not model_id:
        raise RuntimeError(
            f"{cfg['model_env']} is empty; set it to the exact provider model ID."
        )
    cfg["model_id"] = model_id
    return cfg


def _prompt_sha256() -> str:
    material = json.dumps(
        {
            "version": PROMPT_VERSION,
            "answer": SYSTEM_ANSWER,
            "partial": SYSTEM_PARTIAL,
            "abstain": SYSTEM_ABSTAIN,
            "user_template": USER_PROMPT_TEMPLATE,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def load_stage_a(path: Path, n_rows: int | None = None) -> tuple[pd.DataFrame, str]:
    """Load and validate frozen Stage A evidence without contacting Neo4j."""
    if not path.is_file():
        raise FileNotFoundError(f"Stage A file not found: {path}")
    source_hash = _source_sha256(path)
    if (
        path.resolve() == RETAINED_STAGE_A_CSV.resolve()
        and source_hash != EXPECTED_RELEASE_STAGE_A_SHA256
    ):
        raise ValueError(
            "The frozen release Stage A checksum changed. Refusing to run "
            f"with {source_hash}; expected "
            f"{EXPECTED_RELEASE_STAGE_A_SHA256}."
        )
    base_df = pd.read_csv(path)
    missing = sorted(REQUIRED_STAGE_A_COLUMNS.difference(base_df.columns))
    if missing:
        raise ValueError(f"Stage A file is missing columns: {missing}")
    if base_df.empty:
        raise ValueError("Stage A file contains no rows.")
    if base_df["row_id"].isna().any() or base_df["row_id"].duplicated().any():
        raise ValueError("Stage A row_id values must be present and unique.")
    labels = set(base_df["ground_truth"].astype(str).str.strip().str.lower())
    if not labels.issubset({"okay", "not_okay"}):
        raise ValueError(f"Unexpected Stage A ground-truth labels: {labels}")
    states = set(base_df["agent_state"].astype(str).str.strip().str.upper())
    if not states.issubset({"ANSWER", "PARTIAL", "ABSTAIN"}):
        raise ValueError(f"Unexpected Stage A agent states: {states}")
    versions = sorted(base_df["algorithm_version"].dropna().astype(str).unique())
    if len(versions) != 1:
        raise ValueError(
            f"Stage A must contain exactly one algorithm version; found {versions}"
        )
    if n_rows is not None:
        if n_rows < 1:
            raise ValueError("--n must be at least 1.")
        base_df = base_df.head(n_rows).copy()
    print(
        f"Loaded frozen Stage A: {path} | rows={len(base_df)} | "
        f"algorithm={versions[0]} | sha256={source_hash}"
    )
    return base_df, source_hash


def _atomic_write_csv(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if "row_id" in frame:
        frame = frame.sort_values("row_id", kind="stable")
    temporary = output.with_suffix(output.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(output)


def _atomic_write_json(payload: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def _metric_summary(out_df: pd.DataFrame) -> dict:
    valid_labels = {"okay", "not_okay"}
    scored = out_df[
        out_df["prediction"].astype(str).str.lower().isin(valid_labels)
    ].copy()
    tp = int(
        ((scored.prediction == "not_okay")
         & (scored.ground_truth == "not_okay")).sum()
    )
    tn = int(
        ((scored.prediction == "okay")
         & (scored.ground_truth == "okay")).sum()
    )
    fp = int(
        ((scored.prediction == "not_okay")
         & (scored.ground_truth == "okay")).sum()
    )
    fn = int(
        ((scored.prediction == "okay")
         & (scored.ground_truth == "not_okay")).sum()
    )
    n_total = len(out_df)
    n_scored = len(scored)
    accuracy = (tp + tn) / max(n_scored, 1)
    internal_abstain = scored["agent_state"].eq("ABSTAIN")
    n_internal_abstain = int(internal_abstain.sum())
    strict_correct = (
        scored["prediction"].eq(scored["ground_truth"]) & ~internal_abstain
    )
    abstain_penalized_accuracy = strict_correct.sum() / max(n_total, 1)
    non_abstain_rows = scored[~internal_abstain]
    selective_accuracy = (
        non_abstain_rows["prediction"].eq(
            non_abstain_rows["ground_truth"]
        ).mean()
        if len(non_abstain_rows) else 0.0
    )
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    mcc_den = math.sqrt(
        max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0)
    )
    return {
        "n_total": n_total,
        "n_scored": n_scored,
        "missing_prediction_n": n_total - n_scored,
        "accuracy": accuracy,
        "mcc": ((tp * tn) - (fp * fn)) / mcc_den if mcc_den else 0.0,
        "f1_not_ok": f1,
        "precision_not_ok": precision,
        "recall_not_ok": recall,
        "fn_rate": fn / max(tp + fn, 1),
        "fp_rate": fp / max(tn + fp, 1),
        "internal_abstain_n_scored": n_internal_abstain,
        "selective_accuracy": selective_accuracy,
        "abstain_penalized_accuracy": abstain_penalized_accuracy,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def run_final_model_sweep(
    base_df: pd.DataFrame,
    model_key: str,
    stage_a_sha256: str,
    *,
    resume: bool = False,
    overwrite: bool = False,
    checkpoint_every: int = 10,
    dry_run: bool = False,
) -> None:
    cfg = _resolved_model_config(model_key)
    output_name = cfg["out"]
    if len(base_df) != 487:
        output_path = Path(output_name)
        output_name = (
            f"{output_path.stem}__n{len(base_df)}{output_path.suffix}"
        )
    out_csv = OUT_DIR / output_name
    manifest_path = out_csv.with_suffix(".manifest.json")
    prompt_hash = _prompt_sha256()
    run_started = datetime.now(timezone.utc).isoformat()
    base_row_ids = {int(value) for value in base_df["row_id"]}
    rows_out: list[dict] = []

    if out_csv.exists():
        if overwrite:
            print(f"Overwriting existing output: {out_csv}")
        elif resume:
            existing = pd.read_csv(out_csv).to_dict(orient="records")
            required_metadata = {
                "stage_a_sha256": stage_a_sha256,
                "prompt_sha256": prompt_hash,
                "requested_model_id": cfg["model_id"],
                "provider": cfg["provider"],
            }
            for field, expected in required_metadata.items():
                values = {str(row.get(field, "")) for row in existing}
                if values != {str(expected)}:
                    raise ValueError(
                        f"Cannot resume {out_csv}: {field} is {values}, "
                        f"expected {expected!r}."
                    )
            existing_ids = [int(row["row_id"]) for row in existing]
            if len(existing_ids) != len(set(existing_ids)):
                raise ValueError(f"Cannot resume {out_csv}: duplicate row_id.")
            if not set(existing_ids).issubset(base_row_ids):
                raise ValueError(
                    f"Cannot resume {out_csv}: it contains unknown row_id values."
                )
            valid_labels = {"okay", "not_okay"}
            rows_out = [
                row for row in existing
                if str(row.get("prediction", "")).strip().lower()
                in valid_labels
            ]
            retry_count = len(existing) - len(rows_out)
            print(
                f"Resuming {out_csv} with {len(rows_out)} scored rows; "
                f"{retry_count} missing/invalid rows will be retried."
            )
        else:
            raise FileExistsError(
                f"Output already exists: {out_csv}. Use --resume to continue "
                "or --overwrite to replace it."
            )

    completed_ids = {int(row["row_id"]) for row in rows_out}
    remaining = len(base_df) - len(completed_ids)
    print(
        f"\n=== Final model: {model_key} | provider={cfg['provider']} | "
        f"requested_id={cfg['model_id']} | remaining_rows={remaining} ==="
    )
    if dry_run:
        print("Dry run only: no API client created and no output written.")
        return

    client = get_client(cfg["provider"])
    manifest = {
        "runner_version": RUNNER_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_hash,
        "stage_a_sha256": stage_a_sha256,
        "stage_a_algorithm_versions": sorted(
            base_df["algorithm_version"].dropna().astype(str).unique()
        ),
        "provider": cfg["provider"],
        "requested_model_id": cfg["model_id"],
        "model_key": model_key,
        "python_version": platform.python_version(),
        "started_utc": run_started,
        "status": "running",
        "target_rows": len(base_df),
        "completed_rows": len(rows_out),
    }
    _atomic_write_json(manifest, manifest_path)

    status = "running"
    error_message = ""
    try:
        for _, row in base_df.iterrows():
            row_id = int(row["row_id"])
            if row_id in completed_ids:
                continue
            agent_state = str(row["agent_state"])
            system = _select_system(agent_state)
            user = _final_user_prompt(row)
            raw, returned_model_id = call_llm(
                client, cfg["model_id"], cfg["provider"], system, user,
                MAX_TOKENS_FIRST_TRY,
            )
            fallback = {"OKAY": "okay", "NOT OKAY": "not_okay"}.get(
                row["symbolic_decision"], "not_okay"
            )
            decision, confidence, reasoning, invalid, raw_out = (
                _parse_decision(raw, fallback)
            )
            if invalid:
                raw, retry_model_id = call_llm(
                    client, cfg["model_id"], cfg["provider"], system, user,
                    MAX_TOKENS_RETRY,
                )
                returned_model_id = retry_model_id or returned_model_id
                decision, confidence, reasoning, invalid, raw_out = (
                    _parse_decision(raw, fallback)
                )

            api_error = ""
            if invalid:
                # Do not convert an invalid/missing model response into a
                # scored symbolic prediction.
                api_error = str(raw_out or "invalid model response")[:400]
                decision = ""
                confidence = ""
                reasoning = ""

            ground_truth = str(row["ground_truth"]).strip().lower()
            rows_out.append({
                **row.to_dict(),
                "runner_version": RUNNER_VERSION,
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": prompt_hash,
                "stage_a_sha256": stage_a_sha256,
                "provider": cfg["provider"],
                "requested_model_id": cfg["model_id"],
                "provider_returned_model_id": returned_model_id,
                "prediction": decision,
                "confidence": confidence,
                "reasoning": reasoning,
                "invalid_response": invalid,
                "used_fallback": False,
                "correct": (decision == ground_truth) if decision else None,
                "api_error": api_error,
                "raw_llm_output": str(raw_out)[:400],
            })
            completed_ids.add(row_id)

            if len(rows_out) % checkpoint_every == 0:
                _atomic_write_csv(rows_out, out_csv)
                manifest["completed_rows"] = len(rows_out)
                _atomic_write_json(manifest, manifest_path)
                print(
                    f"  [{model_key}] checkpoint "
                    f"{len(rows_out)}/{len(base_df)} rows"
                )
        status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
        error_message = "KeyboardInterrupt"
        raise
    except Exception as exc:
        status = "error"
        error_message = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rows_out:
            _atomic_write_csv(rows_out, out_csv)
        manifest["completed_rows"] = len(rows_out)
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if error_message:
            manifest["error"] = error_message
        if rows_out:
            manifest["metrics"] = _metric_summary(pd.DataFrame(rows_out))
            if (
                status == "complete"
                and manifest["metrics"]["missing_prediction_n"] > 0
            ):
                status = "complete_with_missing"
        manifest["status"] = status
        _atomic_write_json(manifest, manifest_path)

    out_df = pd.DataFrame(rows_out)
    metrics = _metric_summary(out_df)
    print(f"  Saved: {out_csv}")
    print(
        f"  Scored={metrics['n_scored']}/{metrics['n_total']} "
        f"missing={metrics['missing_prediction_n']} "
        f"Accuracy={100*metrics['accuracy']:.1f}% "
        f"MCC={metrics['mcc']:.3f} "
        f"NOT_OK F1={metrics['f1_not_ok']:.3f} "
        f"precision={metrics['precision_not_ok']:.3f} "
        f"recall={metrics['recall_not_ok']:.3f}"
    )
    print(
        f"  Abstain-penalized accuracy="
        f"{100*metrics['abstain_penalized_accuracy']:.1f}% "
        f"Selective accuracy={100*metrics['selective_accuracy']:.1f}% "
        f"Internal abstain among scored="
        f"{metrics['internal_abstain_n_scored']}/{metrics['n_scored']}"
    )
    print(
        f"  TP={metrics['tp']} TN={metrics['tn']} "
        f"FP={metrics['fp']} FN={metrics['fn']} "
        f"FN-rate={100*metrics['fn_rate']:.1f}% "
        f"FP-rate={100*metrics['fp_rate']:.1f}%"
    )


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run final food models against frozen known-context KG evidence. "
            "Neo4j is used only with --rebuild-stage-a."
        )
    )
    parser.add_argument(
        "--n", type=int, default=None, help="Use only the first N rows."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS),
        default=["gpt5"],
        help="One or more final models to run sequentially.",
    )
    parser.add_argument(
        "--stage-a-csv",
        type=Path,
        default=RETAINED_STAGE_A_CSV,
        help=(
            "Frozen Stage A CSV to reuse (default: release-v1 artifact). "
            "No Neo4j or inner-model call is made."
        ),
    )
    parser.add_argument(
        "--rebuild-stage-a",
        action="store_true",
        help=(
            "Rebuild Stage A from the dataset using Neo4j and OPENAI_API_KEY. "
            "Do not use this for the cross-model comparison."
        ),
    )
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--resume",
        action="store_true",
        help="Resume compatible partial model outputs.",
    )
    output_mode.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing model outputs.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Atomically save progress after this many completed rows.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print planned calls without using an API.",
    )
    args = parser.parse_args()

    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1")

    if args.rebuild_stage_a:
        df = pd.read_csv(DATA_CSV)
        if args.n is not None:
            if args.n < 1:
                parser.error("--n must be at least 1")
            df = df.head(args.n)
        print(f"Rebuilding Stage A for {len(df)} rows")
        dataset_sha256 = _source_sha256(DATA_CSV)
        base_df = run_known_context_stage(df, dataset_sha256)
        stage_a_sha256 = _source_sha256(BASE_OUT_CSV)
    else:
        base_df, stage_a_sha256 = load_stage_a(args.stage_a_csv, args.n)

    for model_key in args.models:
        run_final_model_sweep(
            base_df,
            model_key,
            stage_a_sha256,
            resume=args.resume,
            overwrite=args.overwrite,
            checkpoint_every=args.checkpoint_every,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
