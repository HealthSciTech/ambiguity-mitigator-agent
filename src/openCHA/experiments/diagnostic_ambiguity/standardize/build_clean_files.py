"""
Merge Agent, Basic, and RaR diagnostic-ambiguity result files into one
unified schema. ICD10 and category columns are intentionally left BLANK
here. They require an independently reviewed lookup before clinical
interpretation.

Usage:
  python build_clean_files.py --input_dir INPUT --output_dir OUTPUT

Writes 15 standardized files, a combined convenience file, and
``unique_diagnosis_names.csv`` for reference-mapping review.
"""

import argparse
import ast
import json
import pandas as pd
from pathlib import Path

# The unified header, in the exact order agreed on.
UNIFIED_COLUMNS = [
    "idx", "method", "inner_model", "final_model", "patient_id", "conversation",
    "ground_truth", "gt_category", "gt_icd10",
    "prediction_top1", "prediction_top1_icd10", "prediction_top1_category",
    "prediction_top5_1", "prediction_top5_2", "prediction_top5_3", "prediction_top5_4", "prediction_top5_5",
    "prediction_top5_1_icd10", "prediction_top5_2_icd10", "prediction_top5_3_icd10",
    "prediction_top5_4_icd10", "prediction_top5_5_icd10",
    "prediction_top5_1_category", "prediction_top5_2_category", "prediction_top5_3_category",
    "prediction_top5_4_category", "prediction_top5_5_category",
    "top1_exact_match", "top1_category_match", "top1_icd_match",
    "top5_exact_match", "top5_category_match", "top5_icd_match",
    "agent_state", "family_name", "max_belief", "turns", "stop_reason",
    "n_hypotheses_init", "n_hypotheses_final", "entropy_init", "entropy_final",
    "ambiguity_summary", "ambiguity_types", "expansion_done", "candidates_init", "candidates_final",
    "question_log", "u_prime", "clarified_query",
    "prompt", "raw_response", "latency_s", "raw_llm_output", "error",
]

MODEL_BRANDS = {
    "claude-opus-4.8": "claude",
    "gemini-3.1-pro": "gemini",
    "gpt-5.5": "gpt",
    "llama-3.3-70b": "llama",
    "mistral-large": "mistral",
}


def find_models(input_dir: Path):
    """Discover the 15 files by matching each model's brand name against whatever's
    actually in the folder, rather than reconstructing an exact filename -- your
    files don't follow one consistent underscore/period convention (e.g. gpt5.5
    vs claude_opus_4_8), so pattern-guessing breaks. This doesn't."""
    all_csvs = list(input_dir.glob("*.csv"))
    agent_candidates = [p for p in all_csvs if p.name.startswith("diagnostic_ambiguity_") and p.name.endswith("_full.csv")]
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


def parse_top5(raw):
    """Parse Agent's prediction_top5 string-list into a python list, padded/truncated to 5."""
    if not isinstance(raw, str) or not raw.strip():
        items = []
    else:
        try:
            items = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            try:
                items = json.loads(raw)
            except Exception:
                items = []
    items = list(items)[:5]
    items += [None] * (5 - len(items))
    return items


def top5_contains(top5_list, ground_truth):
    """Case/whitespace-insensitive check whether ground_truth appears anywhere in top5_list."""
    if not isinstance(ground_truth, str):
        return False
    gt_norm = ground_truth.strip().lower()
    for item in top5_list:
        if isinstance(item, str) and item.strip().lower() == gt_norm:
            return True
    return False


def build_agent_rows(model_key, agent_path, patient_id_lookup):
    df = pd.read_csv(agent_path)
    n = len(df)
    out = pd.DataFrame(index=range(n), columns=UNIFIED_COLUMNS)

    out["idx"] = df["row_id"]
    out["method"] = "agentic"
    out["inner_model"] = df.get("inner_model")
    out["final_model"] = model_key  # use the clean canonical name, not the buggy final_model column
    # patient_id isn't in the Agent files -- pull from the Basic file for this model, same row order
    out["patient_id"] = patient_id_lookup.reindex(range(n)).values
    out["conversation"] = df["conversation"]

    out["ground_truth"] = df["ground_truth"]
    out["gt_category"] = df.get("gt_category")  # kept for now -- see note below
    out["gt_icd10"] = ""  # left blank on purpose, will be filled by the resolver

    # NOTE: prediction_top1 vs official_prediction disagree on ~28.8% of rows.
    # Using official_prediction as canonical (the pipeline's post-fallback answer).
    # Flag this choice for review.
    out["prediction_top1"] = df["official_prediction"]
    out["prediction_top1_icd10"] = ""
    out["prediction_top1_category"] = ""

    top5_parsed = df["prediction_top5"].apply(parse_top5)
    for i in range(5):
        out[f"prediction_top5_{i+1}"] = top5_parsed.apply(lambda x: x[i])
        out[f"prediction_top5_{i+1}_icd10"] = ""
        out[f"prediction_top5_{i+1}_category"] = ""

    out["top1_exact_match"] = [
        isinstance(pred, str)
        and isinstance(gold, str)
        and pred.strip().casefold() == gold.strip().casefold()
        for pred, gold in zip(
            out["prediction_top1"], out["ground_truth"]
        )
    ]
    out["top1_category_match"] = ""  # depends on resolved category -- recompute later
    out["top1_icd_match"] = ""       # depends on resolved icd10 -- recompute later

    out["top5_exact_match"] = [
        top5_contains(t5, gt) for t5, gt in zip(top5_parsed, df["ground_truth"])
    ]
    out["top5_category_match"] = ""
    out["top5_icd_match"] = ""

    for col in ["agent_state", "family_name", "max_belief", "turns", "stop_reason",
                "n_hypotheses_init", "n_hypotheses_final", "entropy_init", "entropy_final",
                "ambiguity_summary", "ambiguity_types", "expansion_done",
                "candidates_init", "candidates_final", "question_log", "u_prime", "clarified_query"]:
        out[col] = df.get(col)

    out["prompt"] = ""
    out["raw_response"] = ""
    out["latency_s"] = ""
    out["raw_llm_output"] = df.get("raw_llm_output")
    # No native error column in Agent files -- treat "fallback was triggered" as a proxy signal
    if "llm_fallback_prediction" in df.columns:
        out["error"] = df["llm_fallback_prediction"].notna() & (df["llm_fallback_prediction"].astype(str).str.strip() != "")
    else:
        out["error"] = ""

    return out


def build_base_rar_rows(model_key, path, method_label):
    df = pd.read_csv(path)
    n = len(df)
    out = pd.DataFrame(index=range(n), columns=UNIFIED_COLUMNS)

    out["idx"] = df["idx"]
    out["method"] = method_label
    out["inner_model"] = ""  # not applicable -- single-shot, no inner pipeline model
    out["final_model"] = model_key
    out["patient_id"] = df["patient_id"]
    out["conversation"] = df["question"]

    out["ground_truth"] = df["gold_pathology"]
    out["gt_category"] = ""  # not present in these files -- will be filled by resolver / join
    out["gt_icd10"] = ""     # left blank on purpose -- old gold_icd10 disagreed with Agent files 46.6% of the time

    out["prediction_top1"] = df["predicted_label"]
    out["prediction_top1_icd10"] = ""
    out["prediction_top1_category"] = ""

    for i in range(1, 6):
        out[f"prediction_top5_{i}"] = df.get(f"pred_{i}")
        out[f"prediction_top5_{i}_icd10"] = ""
        out[f"prediction_top5_{i}_category"] = ""

    out["top1_exact_match"] = [
        isinstance(pred, str)
        and isinstance(gold, str)
        and pred.strip().casefold() == gold.strip().casefold()
        for pred, gold in zip(
            out["prediction_top1"], out["ground_truth"]
        )
    ]
    out["top1_category_match"] = ""
    out["top1_icd_match"] = ""

    top5_values = [
        [
            df[f"pred_{i}"].iloc[row_index]
            if f"pred_{i}" in df.columns else None
            for i in range(1, 6)
        ]
        for row_index in range(n)
    ]
    out["top5_exact_match"] = [
        top5_contains(predictions, gold)
        for predictions, gold in zip(
            top5_values, out["ground_truth"]
        )
    ]
    out["top5_category_match"] = ""
    out["top5_icd_match"] = ""

    # Agent-only columns -- not applicable for basic/rar
    for col in ["agent_state", "family_name", "max_belief", "turns", "stop_reason",
                "n_hypotheses_init", "n_hypotheses_final", "entropy_init", "entropy_final",
                "ambiguity_summary", "ambiguity_types", "expansion_done",
                "candidates_init", "candidates_final", "question_log", "u_prime", "clarified_query"]:
        out[col] = ""

    out["prompt"] = df.get("prompt")
    out["raw_response"] = df.get("raw_response")
    out["latency_s"] = df.get("latency_s")
    out["raw_llm_output"] = ""
    out["error"] = df.get("error")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Folder containing all 15 raw uploaded CSVs")
    ap.add_argument("--output_dir", required=True, help="Where to write the 15 clean files + combined_all.csv + unique_diagnosis_names.csv")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = find_models(input_dir)

    all_frames = []
    unique_names = set()

    for model_key, files in models.items():
        basic_df_raw = pd.read_csv(files["basic"])
        patient_id_lookup = basic_df_raw["patient_id"]

        agent_out = build_agent_rows(model_key, files["agent"], patient_id_lookup)
        basic_out = build_base_rar_rows(model_key, files["basic"], "basic")
        rar_out = build_base_rar_rows(model_key, files["rar"], "rar")

        for label, frame in [("agentic", agent_out), ("basic", basic_out), ("rar", rar_out)]:
            fname = f"{model_key}__{label}.csv"
            frame.to_csv(out_dir / fname, index=False)
            all_frames.append(frame)
            print(f"wrote {fname}  ({len(frame)} rows)")

        # collect unique diagnosis names for the resolver step
        for frame in [agent_out, basic_out, rar_out]:
            for col in ["ground_truth"] + [f"prediction_top5_{i}" for i in range(1, 6)]:
                unique_names.update(frame[col].dropna().astype(str).str.strip())
        unique_names.update(agent_out["prediction_top1"].dropna().astype(str).str.strip())
        unique_names.update(basic_out["prediction_top1"].dropna().astype(str).str.strip())
        unique_names.update(rar_out["prediction_top1"].dropna().astype(str).str.strip())

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(out_dir / "combined_all.csv", index=False)
    print(f"wrote combined_all.csv ({len(combined)} rows)")

    unique_names.discard("")
    names_df = pd.DataFrame(sorted(unique_names), columns=["diagnosis_name"])
    names_df.to_csv(out_dir / "unique_diagnosis_names.csv", index=False)
    print(f"wrote unique_diagnosis_names.csv ({len(names_df)} unique names needing ICD10/category resolution)")


if __name__ == "__main__":
    main()
