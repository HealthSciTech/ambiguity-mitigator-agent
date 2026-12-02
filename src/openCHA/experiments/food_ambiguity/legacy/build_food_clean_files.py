"""ARCHIVED release_v1 standardizer.

The archived script used inconsistent positive-class conventions across raw
Agent and Basic/RaR inputs. Do not use it for new metrics; use the release
evaluator at ``openCHA/experiments/evaluate_release.py`` instead.

Merge food-safety Agent, Basic, and RaR result files into one unified schema,
same spirit as the diagnostic standardize pipeline but adapted for a binary
decision task (OK / NOT_OK) instead of top-5 diagnosis ranking.

No ICD10/category resolution step is needed here -- food safety has no
naming-ambiguity problem like diagnosis names did.

Usage:
    python3 build_food_clean_files.py \
        --input_dir <folder with all 15 raw food CSVs> \
        --output_dir <folder to write the 15 clean files + combined_all.csv>
"""

import argparse
import pandas as pd
from pathlib import Path

UNIFIED_COLUMNS = [
    "idx", "method", "final_model",
    "ambiguous_query", "patient_context", "conversation",
    "ground_truth", "prediction_top1", "top1_exact_match",
    "tp", "tn", "fp", "fn",
    "confidence", "sym_state", "sym_confidence", "used_fallback",
    "food_items", "cond_names_kg", "food_properties", "risky_evidence", "safe_evidence", "reasoning",
    "question_used", "refined_question",
    "prompt", "raw_response", "latency_s", "raw_llm_output", "error",
]

MODEL_BRANDS = {
    "claude-opus-4.8": "claude",
    "gemini-3.1-pro": "gemini",
    "gpt-5.5": "gpt",
    "llama-3.3-70b": "llama",
    "mistral-large": "mistral",
}

# Positive class for tp/tn/fp/fn, confirmed empirically against the Agent files'
# own tp/tn/fp/fn columns: positive = "OK" (NOT "NOT_OK", which would be the more
# intuitive "risk-positive" convention -- double-checked against real rows before
# assuming this).
POSITIVE_CLASS = "OK"


def find_models(input_dir: Path):
    """Discover the 15 food files by brand-name matching -- robust to whatever
    underscore/period/hyphen convention the filenames happen to use."""
    all_csvs = list(input_dir.glob("*.csv"))
    agent_candidates = [p for p in all_csvs if p.name.startswith("food_") and p.name.endswith("_full.csv")]
    basic_candidates = [p for p in all_csvs if p.name.endswith("__basic.csv")]
    rar_candidates = [p for p in all_csvs if p.name.endswith("__rar.csv")]

    def match_one(candidates, brand, label, model_key):
        matches = [p for p in candidates if brand in p.name.lower()]
        if len(matches) == 0:
            raise FileNotFoundError(
                f"No {label} file found for {model_key} (looked for '{brand}' in filename) "
                f"among: {[p.name for p in candidates]}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Multiple {label} files matched brand '{brand}' for {model_key}: "
                f"{[p.name for p in matches]} -- ambiguous, please rename to disambiguate."
            )
        return matches[0]

    models = {}
    for model_key, brand in MODEL_BRANDS.items():
        models[model_key] = {
            "agent": match_one(agent_candidates, brand, "agent", model_key),
            "basic": match_one(basic_candidates, brand, "basic", model_key),
            "rar": match_one(rar_candidates, brand, "rar", model_key),
        }
    return models


def normalize_decision(v):
    """okay/not_okay (Agent vocabulary) -> OK/NOT_OK (Basic/RaR vocabulary, used as canonical)."""
    if not isinstance(v, str):
        return v
    v = v.strip().lower()
    if v == "okay":
        return "OK"
    if v == "not_okay":
        return "NOT_OK"
    return v.strip().upper()


def build_agent_rows(model_key, agent_path):
    df = pd.read_csv(agent_path)
    n = len(df)
    out = pd.DataFrame(index=range(n), columns=UNIFIED_COLUMNS)

    out["idx"] = df["row_id"]
    out["method"] = "agentic"
    out["final_model"] = model_key  # canonical name, not whatever's in df['model']/df['model_key']

    out["ambiguous_query"] = df["ambiguous_query"]
    out["patient_context"] = df["patient_context"]
    out["conversation"] = df["query"]

    out["ground_truth"] = df["ground_truth"].apply(normalize_decision)
    out["prediction_top1"] = df["prediction"].apply(normalize_decision)
    out["top1_exact_match"] = df["correct"]

    out["tp"] = df["tp"]
    out["tn"] = df["tn"]
    out["fp"] = df["fp"]
    out["fn"] = df["fn"]

    out["confidence"] = df.get("confidence")
    out["sym_state"] = df.get("sym_state")
    out["sym_confidence"] = df.get("sym_confidence")
    out["used_fallback"] = df.get("used_fallback")  # NaN for claude/llama/mistral, which don't have this column

    out["food_items"] = df.get("food_items")
    out["cond_names_kg"] = df.get("cond_names_kg")
    out["food_properties"] = df.get("food_properties")
    out["risky_evidence"] = df.get("risky_evidence")
    out["safe_evidence"] = df.get("safe_evidence")
    out["reasoning"] = df.get("reasoning")

    out["question_used"] = ""
    out["refined_question"] = ""
    out["prompt"] = ""
    out["raw_response"] = ""
    out["latency_s"] = ""
    out["raw_llm_output"] = df.get("raw_llm_output")
    out["error"] = ""

    # NOTE: GPT-5.5's agent file has extra voting/self-consistency columns
    # (mode, n_samples, votes_okay, votes_not_okay, vote_agreement, sym_reason) --
    # intentionally dropped per confirmation these are stale/not part of the
    # final single-shot method used across all 5 models.

    return out


def derive_confusion(gold, pred):
    if not isinstance(gold, str) or not isinstance(pred, str):
        return (pd.NA, pd.NA, pd.NA, pd.NA)
    tp = int(gold == POSITIVE_CLASS and pred == POSITIVE_CLASS)
    tn = int(gold != POSITIVE_CLASS and pred != POSITIVE_CLASS)
    fp = int(gold != POSITIVE_CLASS and pred == POSITIVE_CLASS)
    fn = int(gold == POSITIVE_CLASS and pred != POSITIVE_CLASS)
    return tp, tn, fp, fn


def build_base_rar_rows(model_key, path, method_label):
    df = pd.read_csv(path)
    n = len(df)
    out = pd.DataFrame(index=range(n), columns=UNIFIED_COLUMNS)

    out["idx"] = df["idx"]
    out["method"] = method_label
    out["final_model"] = model_key

    out["ambiguous_query"] = df["ambiguous_query"]
    out["patient_context"] = df["patient_context"]
    out["conversation"] = df["query"]

    out["ground_truth"] = df["gold_decision"].apply(normalize_decision)
    out["prediction_top1"] = df["predicted_decision"].apply(normalize_decision)
    out["top1_exact_match"] = df["correct"].astype(bool)

    confusion = [derive_confusion(g, p) for g, p in zip(out["ground_truth"], out["prediction_top1"])]
    out["tp"] = [c[0] for c in confusion]
    out["tn"] = [c[1] for c in confusion]
    out["fp"] = [c[2] for c in confusion]
    out["fn"] = [c[3] for c in confusion]

    # Agent-only fields -- not applicable
    for col in ["confidence", "sym_state", "sym_confidence", "used_fallback",
                "food_items", "cond_names_kg", "food_properties", "risky_evidence", "safe_evidence", "reasoning"]:
        out[col] = ""

    out["question_used"] = df.get("question_used")
    out["refined_question"] = df.get("refined_question")
    out["prompt"] = df.get("prompt")
    out["raw_response"] = df.get("raw_response")
    out["latency_s"] = df.get("latency_s")
    out["raw_llm_output"] = ""
    out["error"] = df.get("error")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = find_models(input_dir)

    all_frames = []
    for model_key, files in models.items():
        agent_out = build_agent_rows(model_key, files["agent"])
        basic_out = build_base_rar_rows(model_key, files["basic"], "basic")
        rar_out = build_base_rar_rows(model_key, files["rar"], "rar")

        for label, frame in [("agentic", agent_out), ("basic", basic_out), ("rar", rar_out)]:
            fname = f"{model_key}__{label}.csv"
            frame.to_csv(out_dir / fname, index=False)
            all_frames.append(frame)
            print(f"wrote {fname}  ({len(frame)} rows)")

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(out_dir / "combined_all.csv", index=False)
    print(f"wrote combined_all.csv ({len(combined)} rows)")

    # quick unresolved-prediction check (NaN predicted_decision -> tp/tn/fp/fn all NA)
    n_unresolved = combined["prediction_top1"].isna().sum()
    if n_unresolved:
        print(f"NOTE: {n_unresolved} rows had no prediction_top1 (e.g. a failed call) -- "
              f"tp/tn/fp/fn are blank for these, check the 'error' column for those rows.")


if __name__ == "__main__":
    main()
