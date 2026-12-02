"""
STEP 3 (final): apply the canonical diagnosis_lookup.csv dictionary to all 15
clean files, filling every icd10/category column and recomputing the match
flags that depend on them.

Run this after an independently reviewed ``diagnosis_lookup.csv`` is
available. The archived LLM mapping helper is not a source of verified
clinical ground truth.

Usage:
    python3 apply_lookup.py \
        --clean_dir clean \
        --lookup diagnosis_lookup.csv \
        --out_dir final

Writes:
    final/<model>__<method>.csv   (15 files, fully filled)
    final/combined_all.csv        (all 15 stacked)
    final/lookup_coverage_report.csv  (any diagnosis names NOT found in the dictionary)
"""

import argparse
import csv
import pandas as pd
from pathlib import Path

TOP5_SLOTS = [1, 2, 3, 4, 5]


def normalize(name):
    if not isinstance(name, str):
        return ""
    return name.strip().lower()


def load_lookup(lookup_path):
    df = pd.read_csv(lookup_path)
    lookup = {}
    for _, row in df.iterrows():
        key = normalize(row["diagnosis_name"])
        icd10 = row.get("icd10", "")
        category = row.get("category", "")
        icd10 = "" if pd.isna(icd10) else str(icd10).strip()
        category = "" if pd.isna(category) else str(category).strip()
        lookup[key] = (icd10, category)
    return lookup


def get_code(lookup, name, missing_tracker):
    key = normalize(name)
    if not key:
        return "", ""
    if key not in lookup or lookup[key] == ("", ""):
        missing_tracker.add(name.strip())
        return "", ""
    return lookup[key]


def apply_to_file(df, lookup, missing_tracker):
    # --- ground truth ---
    gt_codes = df["ground_truth"].apply(lambda n: get_code(lookup, n, missing_tracker))
    df["gt_icd10"] = gt_codes.apply(lambda t: t[0])
    df["gt_category"] = gt_codes.apply(lambda t: t[1])

    # --- top1 prediction ---
    top1_codes = df["prediction_top1"].apply(lambda n: get_code(lookup, n, missing_tracker))
    df["prediction_top1_icd10"] = top1_codes.apply(lambda t: t[0])
    df["prediction_top1_category"] = top1_codes.apply(lambda t: t[1])

    # --- top5 predictions, each slot ---
    top5_icd_cols = []
    top5_cat_cols = []
    for i in TOP5_SLOTS:
        col = f"prediction_top5_{i}"
        codes = df[col].apply(lambda n: get_code(lookup, n, missing_tracker) if isinstance(n, str) and n.strip() else ("", ""))
        icd_col, cat_col = f"prediction_top5_{i}_icd10", f"prediction_top5_{i}_category"
        df[icd_col] = codes.apply(lambda t: t[0])
        df[cat_col] = codes.apply(lambda t: t[1])
        top5_icd_cols.append(icd_col)
        top5_cat_cols.append(cat_col)

    # --- recompute match flags from the now-canonical values ---
    def norm_eq(a, b):
        return isinstance(a, str) and isinstance(b, str) and a.strip().lower() == b.strip().lower() and a.strip() != ""

    df["top1_category_match"] = [
        norm_eq(p, g) for p, g in zip(df["prediction_top1_category"], df["gt_category"])
    ]
    df["top1_icd_match"] = [
        norm_eq(p, g) for p, g in zip(df["prediction_top1_icd10"], df["gt_icd10"])
    ]

    def any_match(row, cols, gt_col):
        gt_val = row[gt_col]
        if not isinstance(gt_val, str) or not gt_val.strip():
            return False
        return any(norm_eq(row[c], gt_val) for c in cols)

    df["top5_category_match"] = df.apply(lambda r: any_match(r, top5_cat_cols, "gt_category"), axis=1)
    df["top5_icd_match"] = df.apply(lambda r: any_match(r, top5_icd_cols, "gt_icd10"), axis=1)

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_dir", required=True)
    ap.add_argument("--lookup", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    clean_dir = Path(args.clean_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    lookup = load_lookup(args.lookup)
    missing_tracker = set()

    all_frames = []
    for path in sorted(clean_dir.glob("*.csv")):
        if path.name in ("combined_all.csv", "unique_diagnosis_names.csv"):
            continue  # not a per-model result file -- skip sidecar outputs from step 1
        if "__" not in path.name:
            continue  # doesn't match the <model>__<method>.csv pattern, skip defensively
        df = pd.read_csv(path)
        df = apply_to_file(df, lookup, missing_tracker)
        out_path = out_dir / path.name
        df.to_csv(out_path, index=False)
        all_frames.append(df)
        print(f"filled {path.name}  ({len(df)} rows)")

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(out_dir / "combined_all.csv", index=False)
    print(f"wrote combined_all.csv ({len(combined)} rows)")

    with open(out_dir / "lookup_coverage_report.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["diagnosis_name_not_found_in_lookup"])
        for name in sorted(missing_tracker):
            w.writerow([name])
    print(f"{len(missing_tracker)} distinct names had no lookup entry -- see lookup_coverage_report.csv")
    if missing_tracker:
        print("These will have blank icd10/category and count as non-matches in the recomputed flags.")
        print("Review and complete diagnosis_lookup.csv if this list is non-trivial --")
        print("it will only retry names that errored, so this should be cheap.")


if __name__ == "__main__":
    main()
