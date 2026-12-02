"""
Clean the diagnostic uncertainty/repeat-run files (2 probe cases x 500 runs each,
per model). Kept INDEPENDENT from the main diagnostic standardize pipeline --
no ICD10/category re-resolution here, per explicit decision to keep this probe
data separate from the canonical dictionary built for the full test set.

Column names are aligned to the main diagnostic schema where the same concept
exists, so the two are easy to compare, but nothing is merged or resolved
against the canonical dictionary.

Usage:
    python3 build_uncertainty_clean_files.py \
        --input_dir <folder with the 5 agent_uncertainty_diag_*.csv files> \
        --output_dir <folder to write the 5 cleaned files + combined_all.csv>
"""

import argparse
import pandas as pd
from pathlib import Path

UNIFIED_COLUMNS = [
    "idx", "run_idx", "method", "final_model",
    "ground_truth", "gt_category", "gt_icd10",
    "prediction_top1", "prediction_top1_icd10", "prediction_top1_category",
    "prediction_top5_1", "prediction_top5_2", "prediction_top5_3", "prediction_top5_4", "prediction_top5_5",
    "top1_hit", "top1_category_match", "top1_icd_match", "top5_hit",
    "agent_state", "max_belief", "entropy_final",
]

MODEL_BRANDS = {
    "claude-opus-4.8": "claude",
    "gemini-3.1-pro": "gemini",
    "gpt-5.5": "gpt5",
    "llama-3.3-70b": "llama",
    "mistral-large": "mistral",
}


def find_files(input_dir: Path):
    all_csvs = list(input_dir.glob("*.csv"))
    matched = {}
    for model_key, brand in MODEL_BRANDS.items():
        candidates = [p for p in all_csvs if brand in p.name.lower()]
        if len(candidates) == 0:
            raise FileNotFoundError(f"No uncertainty file found for {model_key} (looked for '{brand}')")
        if len(candidates) > 1:
            raise ValueError(f"Multiple files matched '{brand}' for {model_key}: {[p.name for p in candidates]}")
        matched[model_key] = candidates[0]
    return matched


def build_rows(model_key, path):
    df = pd.read_csv(path)
    n = len(df)
    out = pd.DataFrame(index=range(n), columns=UNIFIED_COLUMNS)

    out["idx"] = df["row_id"]
    out["run_idx"] = df["run_idx"]
    out["method"] = "agentic"
    out["final_model"] = model_key  # canonical name, not whatever's in df['model']/df['model_key']

    out["ground_truth"] = df["gold_pathology"]
    out["gt_category"] = df["gt_category"]
    out["gt_icd10"] = df["gt_icd10"]

    out["prediction_top1"] = df["predicted_label"]
    out["prediction_top1_icd10"] = df["predicted_icd10"]
    out["prediction_top1_category"] = df["predicted_category"]

    for i in range(1, 6):
        out[f"prediction_top5_{i}"] = df.get(f"pred_{i}")

    out["top1_hit"] = df["top1_hit"]
    out["top1_category_match"] = df["top1_hit_cat"]
    out["top1_icd_match"] = df["top1_hit_icd"]
    out["top5_hit"] = df["top5_hit"]

    out["agent_state"] = df.get("agent_state")
    out["max_belief"] = df.get("agent_belief")
    out["entropy_final"] = df.get("agent_ent_fin")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = find_files(input_dir)

    all_frames = []
    for model_key, path in files.items():
        out = build_rows(model_key, path)
        fname = f"{model_key}__agentic_uncertainty.csv"
        out.to_csv(out_dir / fname, index=False)
        all_frames.append(out)
        print(f"wrote {fname}  ({len(out)} rows, {out['idx'].nunique()} probe case(s) x up to {out['run_idx'].nunique()} runs)")

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(out_dir / "combined_all.csv", index=False)
    print(f"wrote combined_all.csv ({len(combined)} rows)")


if __name__ == "__main__":
    main()
