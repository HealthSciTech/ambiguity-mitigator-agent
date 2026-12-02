"""Run the diagnosis-style food ambiguity POMDP.

Stage A is shared across final models. Its inner LLM identifies food-specific
ambiguity, proposes terms for KG construction/one-time expansion, rephrases
symbolically selected questions, and synthesizes u'. The symbolic layer alone
selects questions, updates beliefs, and stops. Clarification completeness is
stored only as an audit flag; it is not a prediction class.
During benchmark evaluation, ``patient_context`` is used only as the simulated
answer oracle.

Stage B applies one or more final models to the frozen Stage A evidence.
All new artifacts are written under
``results/food_safety_task/agentic_pomdp_v4``;
historical known-context results are never modified.
"""

from __future__ import annotations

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
from openai import OpenAI

THIS    = Path(__file__).resolve()
SRC_DIR = THIS.parents[3]
sys.path.insert(0, str(SRC_DIR))

from openCHA.tasks.ambiguity.food_ambiguity_task import (
    FoodAmbiguityTask,
)

DATA_CSV = SRC_DIR / "data" / "food_ambiguity_dataset.csv"
OUT_DIR = SRC_DIR / "results" / "food_safety_task" / "agentic_pomdp_v4"
BASE_OUT_CSV = OUT_DIR / "food_pomdp_stage_a.csv"
STAGE_A_MANIFEST = OUT_DIR / "food_pomdp_stage_a.manifest.json"

DELTA = 0.05
ALGORITHM_VERSION = "food-agentic-pomdp-v4-shared-stopping"
RUNNER_VERSION = "food-agentic-pomdp-sweep-v4-2026-07"
PROMPT_VERSION = "food-agentic-pomdp-final-v4"
INNER_MODEL = os.getenv(
    "FOOD_INNER_MODEL",
    os.getenv("SYMPTOM_RESOLVER_MODEL", "gpt-5.5"),
)

MODELS = {
    "gpt5": {
        "model_env": "GPT5_MODEL_ID",
        "default_model_id": "gpt-5.5",
        "provider": "openai",
        "out": "gpt-5.5__pomdp.csv",
    },
    "claude": {
        "model_env": "CLAUDE_MODEL_ID",
        "default_model_id": "claude-opus-4-8",
        "provider": "anthropic",
        "out": "claude-opus-4.8__pomdp.csv",
    },
    "gemini": {
        "model_env": "GEMINI_MODEL_ID",
        "default_model_id": "google/gemini-3.1-pro-preview",
        "provider": "openrouter",
        "out": "gemini-3.1-pro__pomdp.csv",
    },
    "llama": {
        "model_env": "LLAMA_MODEL_ID",
        "default_model_id": "meta-llama/llama-3.3-70b-instruct",
        "provider": "openrouter",
        "out": "llama-3.3-70b__pomdp.csv",
    },
    "mistral": {
        "model_env": "MISTRAL_MODEL_ID",
        "default_model_id": "mistral-large-2512",
        "provider": "mistral",
        "out": "mistral-large__pomdp.csv",
    },
}

MAX_TOKENS_FIRST_TRY = 1600
MAX_TOKENS_RETRY     = 2400


def model_config(model_key: str) -> dict:
    config = dict(MODELS[model_key])
    config["model_id"] = os.getenv(
        config["model_env"], config["default_model_id"]
    ).strip()
    if not config["model_id"]:
        raise RuntimeError(
            f"Set {config['model_env']} to the exact provider model ID."
        )
    return config


def get_client(provider: str):
    if provider == "openai":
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
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key: raise RuntimeError("OPENROUTER_API_KEY not set")
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")


SYSTEM_RESOLVED = """You are a clinical dietitian verifying a binary
food-safety decision.
The symbolic ambiguity agent asked the patient clarification questions and
completed its clarification path. Use only the disclosed answers, the food
query, and the supplied KG evidence. Do not assume undisclosed conditions.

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

SYSTEM_LIMITED = """You are a clinical dietitian making the required binary
food-safety judgment after a bounded clarification process. Use only the
visible query, disclosed clarification answers, remaining KG hypotheses,
ingredients, preparation, and food properties. Do not assume an undisclosed
condition. Use low confidence when essential information remains missing.
Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence"}"""


def _select_system(resolution_complete: bool) -> str:
    return SYSTEM_RESOLVED if resolution_complete else SYSTEM_LIMITED


def call_llm(client, model_id, provider, system, user, max_tokens):
    for attempt in range(3):
        try:
            if provider == "anthropic":
                resp = client.messages.create(
                    model=model_id, max_tokens=max_tokens, system=system,
                    messages=[{"role": "user", "content": user}],
                )
                raw = resp.content[0].text if resp.content else ""
                time.sleep(0.3)
                return raw
            elif provider == "mistral":
                resp = client.chat.complete(
                    model=model_id, max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                )
                return resp.choices[0].message.content or ""
            elif provider == "openai":
                # GPT-5.5 needs the responses API first — chat.completions
                # alone produced used_fallback=10/10 on a first smoke test
                # (empty/unparseable content), matching what
                # test_agentic_gpt5.py already found on the diagnostic side.
                try:
                    resp = client.responses.create(
                        model=model_id,
                        input=f"{system}\n\n{user}",
                        max_output_tokens=max_tokens,
                    )
                    raw = getattr(resp, "output_text", "") or ""
                    if raw.strip():
                        return raw
                except Exception:
                    pass
                resp = client.chat.completions.create(
                    model=model_id, max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                )
                return resp.choices[0].message.content or ""
            else:
                # openrouter — shared chat.completions shape
                resp = client.chat.completions.create(
                    model=model_id, max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                )
                return resp.choices[0].message.content or ""
        except Exception as e:
            if attempt == 2:
                return f"ERROR: {e}"
            time.sleep(1.0)
    return ""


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values("row_id", kind="stable")
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def stage_a_summary(frame: pd.DataFrame) -> dict:
    turns = pd.to_numeric(frame["turns"], errors="coerce").fillna(0)
    entropy_reduction = (
        pd.to_numeric(frame["entropy_init"], errors="coerce").fillna(0)
        - pd.to_numeric(frame["entropy_final"], errors="coerce").fillna(0)
    )
    expansion = (
        frame.get("expansion_done", pd.Series(False, index=frame.index))
        .astype(str).str.lower().eq("true")
    )
    family_questions = pd.to_numeric(
        frame.get(
            "n_family_questions", pd.Series(0, index=frame.index)
        ),
        errors="coerce",
    ).fillna(0)
    leaf_questions = pd.to_numeric(
        frame.get(
            "n_leaf_questions", pd.Series(0, index=frame.index)
        ),
        errors="coerce",
    ).fillna(0)
    return {
        "rows": len(frame),
        "resolution_complete_n": int(
            frame["resolution_complete"].astype(str)
            .str.lower().eq("true").sum()
        ),
        "rows_with_questions": int(turns.gt(0).sum()),
        "mean_turns": float(turns.mean()),
        "max_turns": int(turns.max()) if len(turns) else 0,
        "mean_entropy_reduction_bits": float(entropy_reduction.mean()),
        "rows_with_kg_expansion": int(expansion.sum()),
        "family_questions": int(family_questions.sum()),
        "leaf_condition_questions": int(leaf_questions.sum()),
        "rows_with_u_prime": int(
            frame.get("u_prime", pd.Series("", index=frame.index))
            .fillna("").astype(str).str.len().gt(2).sum()
        ),
    }


def print_stage_a_summary(frame: pd.DataFrame) -> None:
    summary = stage_a_summary(frame)
    print(
        "Clarification completed: "
        f"{summary['resolution_complete_n']}/{summary['rows']}"
    )
    print(
        "Clarification: "
        f"{summary['rows_with_questions']}/{summary['rows']} rows, "
        f"mean={summary['mean_turns']:.2f}, max={summary['max_turns']} turns"
    )
    print(
        "Mean entropy reduction: "
        f"{summary['mean_entropy_reduction_bits']:.3f} bits"
    )


def run_pomdp_stage(
    df: pd.DataFrame,
    *,
    inner_client,
    rephrase_questions: bool,
    resume: bool,
    overwrite: bool,
    checkpoint_every: int,
) -> pd.DataFrame:
    """Run the condition-elicitation POMDP without exposing the oracle."""
    existing: list[dict] = []
    if BASE_OUT_CSV.exists():
        if overwrite:
            print(f"Overwriting Stage A: {BASE_OUT_CSV}")
        elif resume:
            prior = pd.read_csv(BASE_OUT_CSV)
            versions = set(prior.get("algorithm_version", pd.Series(dtype=str)))
            if versions != {ALGORITHM_VERSION}:
                raise ValueError(
                    "Cannot resume Stage A generated by a different algorithm: "
                    f"{sorted(versions)}"
                )
            existing = prior.to_dict(orient="records")
            print(f"Resuming Stage A with {len(existing)} completed rows.")
        else:
            raise FileExistsError(
                f"{BASE_OUT_CSV} exists. Use --resume or --overwrite."
            )

    target_ids = set(range(len(df)))
    completed = {int(row["row_id"]) for row in existing}
    if len(completed) != len(existing) or not completed.issubset(target_ids):
        raise ValueError("Existing Stage A has duplicate or invalid row IDs.")

    task = FoodAmbiguityTask()
    rows_out = list(existing)
    manifest = {
        "runner_version": RUNNER_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "dataset": str(DATA_CSV.relative_to(SRC_DIR)),
        "dataset_sha256": sha256_file(DATA_CSV),
        "target_rows": len(df),
        "oracle_field": "patient_context",
        "oracle_usage": "simulated clarification answers only",
        "inner_model": INNER_MODEL if inner_client is not None else None,
        "inner_llm_roles": {
            "ambiguity_analysis": inner_client is not None,
            "kg_hypothesis_construction_and_expansion": (
                inner_client is not None
            ),
            "question_rephrasing": bool(
                inner_client is not None and rephrase_questions
            ),
            "u_prime_synthesis": inner_client is not None,
        },
        "symbolic_question_space": (
            "KG condition-family partitions and leaf conditions"
        ),
        "stopping_rule": {
            "belief_threshold": f"max(b) > {1.0 - DELTA}",
            "zero_information_gain": True,
            "food_terminal_events": [
                "confirmed_risky", "all_denied"
            ],
            "numeric_turn_cap": None,
            "finite_question_pool": True,
        },
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "status": "running",
        "completed_rows": len(rows_out),
    }
    atomic_json(manifest, STAGE_A_MANIFEST)
    status = "running"
    error = ""

    try:
        for row_id, row in df.iterrows():
            if row_id in completed:
                continue
            ambig = str(row["ambiguous_query"])
            context = str(row["patient_context"])
            gt = str(row["decision"]).strip().lower()
            print(f"[{row_id + 1}/{len(df)}] {ambig[:70]!r}")

            result = task.run_benchmark_case(
                food_query=ambig,
                patient_context=context,
                ground_truth=gt,
                delta=DELTA,
                openai_client=inner_client,
                model=INNER_MODEL,
                rephrase=bool(inner_client is not None and rephrase_questions),
                generate_response=False,
            )
            family_question_count = sum(
                item.get("question_type") == "condition_family"
                for item in result["question_log"]
            )
            leaf_question_count = sum(
                item.get("question_type") == "condition"
                for item in result["question_log"]
            )
            rows_out.append({
                "algorithm_version": ALGORITHM_VERSION,
                "row_id": row_id,
                "ambiguous_query": ambig,
                # Retained for evaluation only; never inserted in Stage B prompt.
                "patient_context": context,
                "query": str(row.get("query", "")),
                "ground_truth": gt,
                "food_phrase": result["food_phrase"],
                "food_terms": json.dumps(result.get("food_terms", [])),
                "symbolic_binary_hint": result["decision"] or "",
                "ambiguity_report": json.dumps(
                    result.get("ambiguity_report", {})
                ),
                "expansion_report": json.dumps(
                    result.get("expansion_report", {})
                ),
                "expansion_done": result.get("expansion_done", False),
                "u_prime": json.dumps(result.get("u_prime", {})),
                "u_prime_text": result.get("u_prime_text", ""),
                "resolution_complete": result["resolution_complete"],
                "resolution_status": result["resolution_status"],
                "family_name": result.get("family_name") or "",
                "max_belief": result["max_belief"],
                "n_hypotheses_init": result["n_hypotheses_init"],
                "n_hypotheses_final": result["n_hypotheses_final"],
                "entropy_init": result["entropy_init"],
                "entropy_final": result["entropy_final"],
                "turns": result["turns"],
                "n_family_questions": family_question_count,
                "n_leaf_questions": leaf_question_count,
                "stop_reason": result["stop_reason"],
                "question_log": json.dumps(result["question_log"]),
                "risky_evidence": json.dumps(
                    result.get("risky_evidence", [])
                ),
                "safe_evidence": json.dumps(
                    result.get("safe_evidence", [])
                ),
                "food_properties": json.dumps(
                    result.get("food_properties", [])
                ),
                "needs_clarification": result.get(
                    "needs_clarification", False
                ),
                "clarification_question": (
                    result.get("clarification_question") or ""
                ),
                "candidates_init": json.dumps(result["candidates_init"]),
                "candidates_final": json.dumps(result["candidates_final"]),
                "confirmed_condition": (
                    result.get("confirmed_condition") or ""
                ),
                "ground_truth_cid": result.get("ground_truth_cid") or "",
                "clarified_query": result["clarified_query"],
            })
            completed.add(row_id)
            if len(rows_out) % checkpoint_every == 0:
                atomic_csv(rows_out, BASE_OUT_CSV)
                manifest["completed_rows"] = len(rows_out)
                atomic_json(manifest, STAGE_A_MANIFEST)
                print(f"  checkpoint {len(rows_out)}/{len(df)}")
        status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
        error = "KeyboardInterrupt"
        raise
    except Exception as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rows_out:
            atomic_csv(rows_out, BASE_OUT_CSV)
            manifest["summary"] = stage_a_summary(pd.DataFrame(rows_out))
            manifest["stage_a_sha256"] = sha256_file(BASE_OUT_CSV)
        manifest["status"] = status
        manifest["completed_rows"] = len(rows_out)
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if error:
            manifest["error"] = error
        atomic_json(manifest, STAGE_A_MANIFEST)

    base_df = pd.read_csv(BASE_OUT_CSV)
    print(f"Stage A complete: {BASE_OUT_CSV}")
    print(f"Stage A SHA-256: {sha256_file(BASE_OUT_CSV)}")
    print_stage_a_summary(base_df)
    return base_df


def load_stage_a(n_rows: int | None = None) -> tuple[pd.DataFrame, str]:
    if not BASE_OUT_CSV.is_file():
        raise FileNotFoundError(
            f"True-POMDP Stage A does not exist yet: {BASE_OUT_CSV}"
        )
    frame = pd.read_csv(BASE_OUT_CSV)
    required = {
        "algorithm_version", "row_id", "ground_truth",
        "symbolic_binary_hint", "resolution_complete",
        "clarified_query", "turns", "question_log",
        "entropy_init", "entropy_final", "candidates_init",
        "candidates_final", "ambiguity_report", "expansion_report",
        "u_prime", "u_prime_text",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Stage A is missing columns: {missing}")
    versions = set(frame["algorithm_version"].astype(str))
    if versions != {ALGORITHM_VERSION}:
        raise ValueError(
            f"Expected {ALGORITHM_VERSION}; found {sorted(versions)}"
        )
    if frame["row_id"].isna().any() or frame["row_id"].duplicated().any():
        raise ValueError("Stage A row IDs must be present and unique.")
    if n_rows is not None:
        frame = frame.head(n_rows).copy()
    digest = sha256_file(BASE_OUT_CSV)
    print(
        f"Loaded true-POMDP Stage A: rows={len(frame)} "
        f"algorithm={ALGORITHM_VERSION} sha256={digest}"
    )
    print_stage_a_summary(frame)
    return frame, digest


def metrics(frame: pd.DataFrame) -> dict:
    valid = frame["prediction"].astype(str).isin({"okay", "not_okay"})
    scored = frame[valid].copy()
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
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    denominator = math.sqrt(
        max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0)
    )
    return {
        "n_total": len(frame),
        "n_scored": len(scored),
        "missing_prediction_n": int((~valid).sum()),
        "overall_accuracy": (tp + tn) / max(len(scored), 1),
        "resolution_complete_rate": float(
            frame["resolution_complete"].astype(str)
            .str.lower().eq("true").mean()
        ),
        "mcc": ((tp * tn) - (fp * fn)) / denominator if denominator else 0.0,
        "f1_not_ok": (
            2 * precision * recall / max(precision + recall, 1e-12)
        ),
        "precision_not_ok": precision,
        "recall_not_ok": recall,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def final_user_prompt(row: pd.Series) -> str:
    """Build Stage B input without the hidden benchmark oracle field."""
    return (
        f"Structured evidence bundle u':\n"
        f"{row.get('u_prime_text') or row['clarified_query']}\n\n"
        f"Clarification completed: {row['resolution_complete']}\n"
        f"Symbolic binary hint: "
        f"{row.get('symbolic_binary_hint') or 'none'}\n"
        f"Confirmed condition: {row.get('confirmed_condition') or 'none'}\n"
        f"Clinical family: {row.get('family_name') or 'none'}\n"
        f"Remaining hypotheses: {row.get('candidates_final', '[]')}\n"
        f"Risky KG evidence: {row.get('risky_evidence', '[]')}\n"
        f"Safe KG evidence: {row.get('safe_evidence', '[]')}\n"
        f"Food properties: {row.get('food_properties', '[]')}"
    )


def _prompt_sha256() -> str:
    """Return a stable digest for the frozen Stage B prompt definition."""
    payload = json.dumps(
        {
            "prompt_version": PROMPT_VERSION,
            "system_resolved": SYSTEM_RESOLVED,
            "system_limited": SYSTEM_LIMITED,
            "user_template_fields": [
                "u_prime_text",
                "clarified_query",
                "resolution_complete",
                "symbolic_binary_hint",
                "confirmed_condition",
                "family_name",
                "candidates_final",
                "risky_evidence",
                "safe_evidence",
                "food_properties",
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_final_model_sweep(
    base_df: pd.DataFrame,
    stage_hash: str,
    model_key: str,
    *,
    resume: bool,
    overwrite: bool,
    checkpoint_every: int,
    dry_run: bool,
) -> None:
    cfg = model_config(model_key)
    out_name = cfg["out"]
    if len(base_df) != 487:
        path = Path(out_name)
        out_name = f"{path.stem}__n{len(base_df)}{path.suffix}"
    out_csv = OUT_DIR / out_name
    manifest_path = out_csv.with_suffix(".manifest.json")

    rows_out: list[dict] = []
    target_ids = {int(value) for value in base_df["row_id"]}
    if out_csv.exists():
        if overwrite:
            print(f"Overwriting: {out_csv}")
        elif resume:
            existing = pd.read_csv(out_csv).to_dict(orient="records")
            rows_out = [
                row for row in existing
                if str(row.get("prediction", "")) in {"okay", "not_okay"}
            ]
            ids = [int(row["row_id"]) for row in rows_out]
            if len(ids) != len(set(ids)) or not set(ids).issubset(target_ids):
                raise ValueError(f"Cannot resume {out_csv}: invalid row IDs.")
            print(f"Resuming {model_key} with {len(rows_out)} rows.")
        else:
            raise FileExistsError(
                f"{out_csv} exists. Use --resume or --overwrite."
            )

    completed = {int(row["row_id"]) for row in rows_out}
    print(
        f"\n=== {model_key}: provider={cfg['provider']} "
        f"model={cfg['model_id']} remaining={len(base_df)-len(completed)} ==="
    )
    if dry_run:
        print("Dry run: no API client created and no output written.")
        return

    client = get_client(cfg["provider"])
    manifest = {
        "runner_version": RUNNER_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": _prompt_sha256(),
        "stage_a_sha256": stage_hash,
        "stage_a_algorithm_version": ALGORITHM_VERSION,
        "provider": cfg["provider"],
        "requested_model_id": cfg["model_id"],
        "target_rows": len(base_df),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "status": "running",
        "completed_rows": len(rows_out),
    }
    atomic_json(manifest, manifest_path)
    status = "running"
    error = ""
    try:
        for _, row in base_df.iterrows():
            row_id = int(row["row_id"])
            if row_id in completed:
                continue
            resolution_complete = (
                str(row["resolution_complete"]).strip().lower() == "true"
            )
            system = _select_system(resolution_complete)
            user = final_user_prompt(row)
            raw = call_llm(
                client, cfg["model_id"], cfg["provider"], system, user,
                MAX_TOKENS_FIRST_TRY,
            )
            fallback = {"OKAY": "okay", "NOT OKAY": "not_okay"}.get(
                str(row.get("symbolic_binary_hint", "")), "not_okay"
            )
            decision, confidence, reasoning, invalid, raw_out = (
                _parse_decision(raw, fallback)
            )
            if invalid:
                raw = call_llm(
                    client, cfg["model_id"], cfg["provider"], system, user,
                    MAX_TOKENS_RETRY,
                )
                decision, confidence, reasoning, invalid, raw_out = (
                    _parse_decision(raw, fallback)
                )
            api_error = ""
            if invalid:
                api_error = str(raw_out or "invalid model response")[:400]
                decision = ""
                confidence = ""
                reasoning = ""
            gt = str(row["ground_truth"]).strip().lower()
            rows_out.append({
                **row.to_dict(),
                "runner_version": RUNNER_VERSION,
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": _prompt_sha256(),
                "stage_a_sha256": stage_hash,
                "provider": cfg["provider"],
                "requested_model_id": cfg["model_id"],
                "prediction": decision,
                "confidence": confidence,
                "reasoning": reasoning,
                "invalid_response": invalid,
                "correct": (decision == gt) if decision else None,
                "api_error": api_error,
                "raw_llm_output": str(raw_out)[:400],
            })
            completed.add(row_id)
            if len(rows_out) % checkpoint_every == 0:
                atomic_csv(rows_out, out_csv)
                manifest["completed_rows"] = len(rows_out)
                atomic_json(manifest, manifest_path)
                print(f"  checkpoint {len(rows_out)}/{len(base_df)}")
        status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
        error = "KeyboardInterrupt"
        raise
    except Exception as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rows_out:
            atomic_csv(rows_out, out_csv)
            manifest["metrics"] = metrics(pd.DataFrame(rows_out))
        manifest["status"] = status
        manifest["completed_rows"] = len(rows_out)
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if error:
            manifest["error"] = error
        atomic_json(manifest, manifest_path)

    summary = metrics(pd.DataFrame(rows_out))
    print(f"Saved: {out_csv}")
    print(
        f"Accuracy={100*summary['overall_accuracy']:.1f}% "
        f"MCC={summary['mcc']:.3f} F1={summary['f1_not_ok']:.3f} "
        f"precision={summary['precision_not_ok']:.3f} "
        f"recall={summary['recall_not_ok']:.3f}"
    )
    print(
        "Clarification completion="
        f"{100*summary['resolution_complete_rate']:.1f}%"
    )


def main() -> None:
    global BASE_OUT_CSV, STAGE_A_MANIFEST

    parser = argparse.ArgumentParser(
        description=(
            "Run the food condition-elicitation POMDP and optional final "
            "model sweep without modifying historical results."
        )
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--stage-a-only",
        action="store_true",
        help="Run only KG hypothesis construction and clarification.",
    )
    stage.add_argument(
        "--stage-b-only",
        action="store_true",
        help="Use an existing frozen POMDP Stage A.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS),
        default=list(MODELS),
    )
    parser.add_argument("--n", type=int, default=None)
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--resume", action="store_true")
    output_mode.add_argument("--overwrite", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument(
        "--no-inner-llm",
        action="store_true",
        help=(
            "Use regex food extraction and literal KG question names. "
            "Do not use this flag for the reported diagnosis-parallel run."
        ),
    )
    parser.add_argument(
        "--no-rephrase-questions",
        action="store_true",
        help="Keep literal 'Do you have CONDITION?' question text.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the plan without Neo4j/API connections or writes.",
    )
    args = parser.parse_args()

    if args.n is not None and args.n < 1:
        parser.error("--n must be at least 1")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1")
    if not DATA_CSV.is_file():
        raise FileNotFoundError(f"Food dataset not found: {DATA_CSV}")

    df = pd.read_csv(DATA_CSV)
    required = {
        "ambiguous_query", "patient_context", "query", "decision"
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Food dataset is missing columns: {missing}")
    if args.n is not None:
        df = df.head(args.n).copy()
        BASE_OUT_CSV = OUT_DIR / f"food_pomdp_stage_a__n{len(df)}.csv"
        STAGE_A_MANIFEST = BASE_OUT_CSV.with_suffix(".manifest.json")
    df = df.reset_index(drop=True)

    run_stage_a = not args.stage_b_only
    run_stage_b = not args.stage_a_only
    print("Food POMDP run plan")
    print(f"  Rows: {len(df)}")
    print(f"  Algorithm: {ALGORITHM_VERSION}")
    print(f"  Dataset: {DATA_CSV}")
    print(f"  Stage A output: {BASE_OUT_CSV}")
    print(f"  Stage A: {'run' if run_stage_a else 'reuse'}")
    print(f"  Stage B: {'run' if run_stage_b else 'skip'}")
    print(f"  Models: {', '.join(args.models)}")
    print(f"  Inner model: {'disabled' if args.no_inner_llm else INNER_MODEL}")
    print(
        "  Oracle: patient_context (simulated answers only; not exposed "
        "to question selection or Stage B)"
    )
    print(
        "  NEO4J_PASSWORD: "
        + ("set" if os.getenv("NEO4J_PASSWORD") else "not set")
    )
    print(
        "  OPENAI_API_KEY: "
        + ("set" if os.getenv("OPENAI_API_KEY") else "not set")
    )

    if args.dry_run:
        if not run_stage_a and BASE_OUT_CSV.exists():
            load_stage_a(args.n)
        print("Dry run complete: no API or Neo4j connection was made.")
        return

    inner_client = None
    if run_stage_a and not args.no_inner_llm:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is required for the diagnosis-parallel "
                "Stage A. Use --no-inner-llm only for debugging."
            )
        inner_client = OpenAI(api_key=key)

    if run_stage_a:
        base_df = run_pomdp_stage(
            df,
            inner_client=inner_client,
            rephrase_questions=not args.no_rephrase_questions,
            resume=args.resume,
            overwrite=args.overwrite,
            checkpoint_every=args.checkpoint_every,
        )
        stage_hash = sha256_file(BASE_OUT_CSV)
    else:
        base_df, stage_hash = load_stage_a(args.n)

    if run_stage_b:
        for model_key in args.models:
            run_final_model_sweep(
                base_df,
                stage_hash,
                model_key,
                resume=args.resume,
                overwrite=args.overwrite,
                checkpoint_every=args.checkpoint_every,
                dry_run=False,
            )


if __name__ == "__main__":
    main()
