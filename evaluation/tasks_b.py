#!/usr/bin/env python3
"""Recompute manuscript Tables 3 and 4 entropy from run-level predictions."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    CODES_ROOT,
    METHODS,
    METHOD_LABEL,
    MODEL_SLUGS,
    OUT_DIR,
    binary_entropy,
    dx_agent_path,
    dx_unc_path,
    ensure_out,
    food_unc_path,
    load_food_gt,
    norm_food,
    shannon_entropy,
    write_csv,
    write_json,
)


def _entropy_block(values: list[str]) -> dict:
    c = Counter([v for v in values if v is not None and str(v).strip() != ""])
    total = sum(c.values())
    if total == 0:
        return {
            "n_runs": 0,
            "n_distinct_outputs": 0,
            "modal_output": "",
            "modal_freq": 0,
            "entropy_bits": float("nan"),
            "normalized_entropy": float("nan"),
        }
    modal, freq = c.most_common(1)[0]
    H = shannon_entropy(c.values())
    k = len(c)
    Hn = H / np.log2(k) if k > 1 else 0.0
    return {
        "n_runs": total,
        "n_distinct_outputs": k,
        "modal_output": modal,
        "modal_freq": freq,
        "entropy_bits": H,
        "normalized_entropy": float(Hn),
    }


def run_b1_dx() -> None:
    ensure_out()
    run_rows = []
    ent_rows = []
    for slug, label in MODEL_SLUGS:
        for method in METHODS:
            path = dx_unc_path(slug, method)
            if not path.exists():
                continue
            df = pd.read_csv(path)
            if method == "agentic":
                top1_col = "prediction_top1"
                cat_col = "prediction_top1_category"
                icd_col = "prediction_top1_icd10"
                id_col = "idx"
            else:
                top1_col = "predicted_label" if "predicted_label" in df.columns else "pred_1"
                cat_col = next(
                    (
                        col
                        for col in (
                            "predicted_category",
                            "prediction_top1_category",
                            "pred_1_category",
                        )
                        if col in df.columns
                    ),
                    None,
                )
                icd_col = "predicted_icd10" if "predicted_icd10" in df.columns else "pred_1_icd10"
                id_col = "idx"

            for _, r in df.iterrows():
                top5 = []
                if method == "agentic":
                    top5 = [r.get(f"prediction_top5_{i}", "") for i in range(1, 6)]
                else:
                    top5 = [r.get(f"pred_{i}", "") for i in range(1, 6)]
                run_rows.append({
                    "model": slug,
                    "config": method,
                    "config_label": METHOD_LABEL[method],
                    "item_id": int(r[id_col]),
                    "run_idx": int(r.get("run_idx", 0)),
                    "predicted_top1": r.get(top1_col, ""),
                    "predicted_top5_json": json.dumps([str(x) if pd.notna(x) else "" for x in top5]),
                    "predicted_category": r.get(cat_col, "") if cat_col else "",
                    "predicted_icd": r.get(icd_col, "") if icd_col else "",
                })

            for item_id, g in df.groupby(id_col):
                tops = g[top1_col].astype(str).tolist()
                block = _entropy_block(tops)
                cats = (
                    g[cat_col].astype(str).tolist()
                    if cat_col and cat_col in g.columns
                    else []
                )
                cat_block = _entropy_block(cats) if cats else {
                    "n_distinct_outputs": "",
                    "modal_output": "",
                    "modal_freq": "",
                    "entropy_bits": "",
                    "normalized_entropy": "",
                }
                ent_rows.append({
                    "model": slug,
                    "config": method,
                    "config_label": METHOD_LABEL[method],
                    "item_id": int(item_id),
                    "n_runs": block["n_runs"],
                    "n_distinct_outputs": block["n_distinct_outputs"],
                    "modal_output": block["modal_output"],
                    "modal_freq": block["modal_freq"],
                    "entropy_bits": block["entropy_bits"],
                    "normalized_entropy": block["normalized_entropy"],
                    "n_distinct_categories": cat_block["n_distinct_outputs"],
                    "modal_category": cat_block["modal_output"],
                    "modal_category_freq": cat_block["modal_freq"],
                    "category_entropy_bits": cat_block["entropy_bits"],
                    "category_normalized_entropy": cat_block["normalized_entropy"],
                })
    write_csv("B1_dx_run_level.csv", pd.DataFrame(run_rows))
    write_csv("B1_dx_entropy.csv", pd.DataFrame(ent_rows))
    print(f"B1 dx: {len(run_rows)} run rows, {len(ent_rows)} entropy rows")


def run_b1_food() -> None:
    ensure_out()
    food_gt = load_food_gt()
    run_rows = []
    ent_rows = []
    for slug, label in MODEL_SLUGS:
        for method in METHODS:
            path = food_unc_path(slug, method)
            if not path.exists():
                continue
            df = pd.read_csv(path)
            if method == "agentic":
                id_col = "row_id" if "row_id" in df.columns else "idx"
                pred_col = "prediction"
            else:
                id_col = "idx"
                pred_col = "predicted_decision" if "predicted_decision" in df.columns else "predicted_label"

            for _, r in df.iterrows():
                pred = norm_food(r.get(pred_col, ""))
                item = int(r[id_col])
                run_rows.append({
                    "model": slug,
                    "config": method,
                    "config_label": METHOD_LABEL[method],
                    "item_id": item,
                    "run_idx": int(r.get("run_idx", 0)),
                    "predicted_top1": pred,
                    "predicted_top5_json": "[]",
                    "predicted_category": "",
                    "predicted_icd": "",
                    "dataset_gt": food_gt.get(item, ""),
                })

            for item_id, g in df.groupby(id_col):
                preds = [norm_food(x) for x in g[pred_col].tolist()]
                preds = [p if p else "MISSING" for p in preds]
                block = _entropy_block(preds)
                # also binary entropy from p(NOT_OK)
                p_not = sum(1 for p in preds if p == "NOT_OK") / len(preds) if preds else 0.0
                ent_rows.append({
                    "model": slug,
                    "config": method,
                    "config_label": METHOD_LABEL[method],
                    "item_id": int(item_id),
                    "n_runs": block["n_runs"],
                    "n_distinct_outputs": block["n_distinct_outputs"],
                    "modal_output": block["modal_output"],
                    "modal_freq": block["modal_freq"],
                    "entropy_bits": block["entropy_bits"],
                    "normalized_entropy": block["normalized_entropy"],
                    "p_not_ok": p_not,
                    "binary_entropy_bits": binary_entropy(p_not),
                    "dataset_gt": food_gt.get(int(item_id), ""),
                })
    write_csv("B1_food_run_level.csv", pd.DataFrame(run_rows))
    write_csv("B1_food_entropy.csv", pd.DataFrame(ent_rows))
    print(f"B1 food: {len(run_rows)} run rows, {len(ent_rows)} entropy rows")
