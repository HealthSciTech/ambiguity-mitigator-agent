#!/usr/bin/env python3
"""Per-item predictive entropy over the repeated runs.

Writes B1_*_entropy.csv and B1_*_run_level.csv to results/analysis_out/.
Diagnosis entropy is computed on the output strings exactly as logged
(no case or whitespace normalization; blank outputs are not counted).
"""
import argparse

import pandas as pd

from common import OUT_DIR
from tasks_b import run_b1_dx, run_b1_food

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write available rows even when a required manuscript field is missing.",
    )
    args = parser.parse_args()
    run_b1_dx()
    run_b1_food()
    diagnosis = pd.read_csv(OUT_DIR / "B1_dx_entropy.csv")
    food = pd.read_csv(OUT_DIR / "B1_food_entropy.csv")
    missing = []
    if len(diagnosis) != 30:
        missing.append(f"diagnosis entropy rows={len(diagnosis)}, expected 30")
    elif diagnosis["category_entropy_bits"].isna().any():
        incomplete = diagnosis.loc[
            diagnosis["category_entropy_bits"].isna(),
            ["model", "config", "item_id"],
        ]
        labels = [
            f"{row.model}/{row.config}/item{int(row.item_id)}"
            for row in incomplete.itertuples(index=False)
        ]
        missing.append(
            "diagnosis category mapping is absent for "
            f"{len(labels)} rows: {', '.join(labels)}"
        )
    if len(food) != 30:
        missing.append(f"food entropy rows={len(food)}, expected 30")
    else:
        wrong_food_probes = []
        for (model, config), group in food.groupby(["model", "config"]):
            item_ids = sorted(group["item_id"].astype(int).unique().tolist())
            if item_ids != [5, 98]:
                wrong_food_probes.append(
                    f"{model}/{config}={item_ids}"
                )
        if wrong_food_probes:
            missing.append(
                "food uncertainty probes must be [5, 98], but found "
                + ", ".join(wrong_food_probes)
            )
    if missing and not args.allow_partial:
        raise SystemExit(
            "Incomplete repeated-generation release: " + "; ".join(missing)
        )
