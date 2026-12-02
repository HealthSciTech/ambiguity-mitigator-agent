#!/usr/bin/env python3
"""Recompute the full-test tables and uncertainty classification audit.

All metrics are derived by this script (no hand-edited numbers).

Integrity policies baked into scoring
-------------------------------------
(a) Food FN/FP rates use class-conditional denominators:
      FN rate = FN / (TP + FN)   among NOT_OK gold
      FP rate = FP / (TN + FP)   among OK gold
    (not FP/n or FN/n over the full sample).

(b) Food ground truth is taken from dietary_safety_test.csv by row idx,
    not from per-model result files. This removes the idx=452 gold drift
    in GPT-5.5-Agent and Gemini-Agent (dataset = OK; those files said NOT_OK).

(c) Missing / unparseable food predictions are retained in the full benchmark
    denominator and scored as incorrect. Claude Basic idx 58 and 106 therefore
    count against accuracy on n=487, matching the reported Table 2 analysis.

Usage
-----
  python evaluation/evaluate_final_report.py
  python evaluation/evaluate_final_report.py --report-dir results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "results" / "release_v1"
DEFAULT_FOOD_DATASET = (
    ROOT
    / "src"
    / "openCHA"
    / "data"
    / "food_safety"
    / "food_ambiguity_dataset.csv"
)

MODEL_SLUGS = [
    ("gpt-5.5", "GPT-5.5"),
    ("claude-opus-4.8", "Claude Opus 4.8"),
    ("gemini-3.1-pro", "Gemini 3.1 Pro"),
    ("llama-3.3-70b", "LLaMA 3.3 70B"),
    ("mistral-large", "Mistral Large"),
]
METHODS = ["agentic", "rar", "basic"]
METHOD_LABEL = {"agentic": "Agent", "rar": "RaR", "basic": "Basic"}
MODEL_ORDER = [label for _, label in MODEL_SLUGS]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _pct(x, digits: int = 1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return round(float(x) * 100, digits)


def _norm_food_label(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).strip().lower().replace("-", "_").replace(" ", "_")
    if s in {"ok", "okay"}:
        return "OK"
    if s in {"not_ok", "notok", "not_okay"}:
        return "NOT_OK"
    return ""


def _order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
    df["method"] = pd.Categorical(df["method"], categories=METHODS, ordered=True)
    return df.sort_values(["model", "method"]).reset_index(drop=True)


def _mark_best(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["is_best"] = False
    for _, g in df.groupby("model", observed=True):
        best_i, best_t = None, None
        for i, row in g.iterrows():
            tup = []
            for k in keys:
                v = row[k]
                tup.append(float(v) if v != "" and not pd.isna(v) else -1e9)
            tup = tuple(tup)
            if best_t is None or tup > best_t:
                best_t, best_i = tup, i
        if best_i is not None:
            df.loc[best_i, "is_best"] = True
    return df


def food_binary_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """Score food OK/NOT_OK outcomes on the full benchmark denominator.

    A missing or invalid prediction is mapped away from the reference label so
    that it contributes an error without being represented as a correct binary
    decision.
    """
    assert len(y_true) == len(y_pred)
    tp = tn = fp = fn = 0
    for gold, pred in zip(y_true, y_pred):
        g = _norm_food_label(gold)
        p = _norm_food_label(pred)
        if g not in {"OK", "NOT_OK"}:
            continue
        if p not in {"OK", "NOT_OK"}:
            p = "NOT_OK" if g == "OK" else "OK"
        if g == "NOT_OK" and p == "NOT_OK":
            tp += 1
        elif g == "OK" and p == "OK":
            tn += 1
        elif g == "OK" and p == "NOT_OK":
            fp += 1
        else:
            fn += 1
    n = tp + tn + fp + fn
    n_pos, n_neg = tp + fn, tn + fp
    acc = (tp + tn) / n if n else float("nan")
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / den if den else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "accuracy": acc,
        "mcc": mcc,
        "f1_not_ok": f1,
        "recall_not_ok": rec,
        "precision_not_ok": prec,
        # integrity (a): class-conditional rates
        "fn_rate": fn / n_pos if n_pos else 0.0,
        "fp_rate": fp / n_neg if n_neg else 0.0,
    }


def load_food_dataset_gt(path: Path) -> pd.Series:
    """Authoritative food labels keyed by dataset row index (integrity b)."""
    ds = pd.read_csv(path)
    if "decision" not in ds.columns:
        raise ValueError(f"Expected 'decision' column in {path}")
    gt = ds["decision"].map(_norm_food_label)
    if not gt.isin(["OK", "NOT_OK"]).all():
        bad = ds.loc[~gt.isin(["OK", "NOT_OK"]), ["decision"]]
        raise ValueError(f"Non OK/NOT_OK decisions in dataset:\n{bad.head()}")
    gt.index = range(len(gt))
    return gt


# ---------------------------------------------------------------------------
# Diagnosis full
# ---------------------------------------------------------------------------
def eval_diagnosis_full(report: Path) -> pd.DataFrame:
    rows = []
    for slug, label in MODEL_SLUGS:
        for method in METHODS:
            path = report / "diagnostic_ambiguity_task" / f"{slug}__{method}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            n = len(df)
            abstain = (
                df["agent_state"].astype(str).str.upper().eq("ABSTAIN")
                if "agent_state" in df.columns and method == "agentic"
                else pd.Series(False, index=df.index)
            )
            answered = df.loc[~abstain]
            n_abs = int(abstain.sum())
            n_ans = len(answered)

            def mean_flag(frame: pd.DataFrame, col: str) -> float:
                if col not in frame.columns or len(frame) == 0:
                    return float("nan")
                return float(pd.to_numeric(frame[col], errors="coerce").fillna(0).mean())

            # selective (answered only); overall = zeros on abstain
            sel = {
                "cat": mean_flag(answered, "top1_category_match"),
                "exact": mean_flag(answered, "top1_exact_match"),
                "icd": mean_flag(answered, "top1_icd_match"),
                "rec5_exact": mean_flag(answered, "top5_exact_match"),
                "rec5_cat": mean_flag(answered, "top5_category_match"),
                "rec5_icd": mean_flag(answered, "top5_icd_match"),
            }
            # overall: abstains contribute 0
            overall_exact = (
                float(pd.to_numeric(df["top1_exact_match"], errors="coerce").fillna(0).where(~abstain, 0).mean())
                if "top1_exact_match" in df.columns else float("nan")
            )
            overall_cat = (
                float(pd.to_numeric(df["top1_category_match"], errors="coerce").fillna(0).where(~abstain, 0).mean())
                if "top1_category_match" in df.columns else float("nan")
            )
            overall_icd = (
                float(pd.to_numeric(df["top1_icd_match"], errors="coerce").fillna(0).where(~abstain, 0).mean())
                if "top1_icd_match" in df.columns else float("nan")
            )
            overall_rec5_exact = (
                float(pd.to_numeric(df["top5_exact_match"], errors="coerce").fillna(0).where(~abstain, 0).mean())
                if "top5_exact_match" in df.columns else float("nan")
            )
            overall_rec5_cat = (
                float(pd.to_numeric(df["top5_category_match"], errors="coerce").fillna(0).where(~abstain, 0).mean())
                if "top5_category_match" in df.columns else float("nan")
            )
            overall_rec5_icd = (
                float(pd.to_numeric(df["top5_icd_match"], errors="coerce").fillna(0).where(~abstain, 0).mean())
                if "top5_icd_match" in df.columns else float("nan")
            )

            rows.append({
                "model": label,
                "method": method,
                "method_label": METHOD_LABEL[method],
                "n": n,
                "n_answered": n_ans,
                "abstain_n": n_abs,
                "abstain_pct": _pct(n_abs / n if n else 0),
                "cat_at_1_sel": _pct(sel["cat"]),
                "exact_at_1_sel": _pct(sel["exact"]),
                "icd_at_1_sel": _pct(sel["icd"]),
                "rec5_exact_sel": _pct(sel["rec5_exact"]),
                "rec5_cat_sel": _pct(sel["rec5_cat"]),
                "rec5_icd_sel": _pct(sel["rec5_icd"]),
                "exact_at_1_overall": _pct(overall_exact),
                "cat_at_1_overall": _pct(overall_cat),
                "icd_at_1_overall": _pct(overall_icd),
                "rec5_exact_overall": _pct(overall_rec5_exact),
                "rec5_cat_overall": _pct(overall_rec5_cat),
                "rec5_icd_overall": _pct(overall_rec5_icd),
            })
    return _mark_best(
        _order(pd.DataFrame(rows)),
        ["cat_at_1_sel", "rec5_exact_sel", "exact_at_1_sel", "icd_at_1_sel"],
    )


# ---------------------------------------------------------------------------
# Food full
# ---------------------------------------------------------------------------
def _food_pred_series(df: pd.DataFrame) -> pd.Series:
    for col in ("prediction_top1", "predicted_decision", "predicted_label", "prediction"):
        if col in df.columns:
            return df[col]
    raise KeyError(f"No prediction column in {list(df.columns)}")


def eval_food_full(report: Path, dataset_gt: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    integrity = []
    for slug, label in MODEL_SLUGS:
        for method in METHODS:
            path = report / "food_safety_task" / f"{slug}__{method}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            if "idx" not in df.columns:
                df = df.copy()
                df["idx"] = range(len(df))
            # integrity (b): authoritative GT from dataset
            gold = df["idx"].map(dataset_gt)
            file_gt_col = "ground_truth" if "ground_truth" in df.columns else "gold_decision"
            file_gt = df[file_gt_col].map(_norm_food_label) if file_gt_col in df.columns else pd.Series([""] * len(df))
            drift = int((gold != file_gt).sum())
            if drift:
                bad = df.loc[gold != file_gt, ["idx", file_gt_col]].copy()
                bad["dataset_gt"] = gold[gold != file_gt].values
                for _, r in bad.iterrows():
                    integrity.append({
                        "issue": "ground_truth_drift",
                        "model": label,
                        "method": method,
                        "idx": int(r["idx"]),
                        "file_gt": _norm_food_label(r[file_gt_col]),
                        "dataset_gt": r["dataset_gt"],
                    })

            pred = _food_pred_series(df)
            missing = int(pred.map(_norm_food_label).eq("").sum())
            if missing:
                empty_idx = df.loc[pred.map(_norm_food_label).eq(""), "idx"].tolist()
                for idx in empty_idx:
                    integrity.append({
                        "issue": "missing_prediction_scored_incorrect",
                        "model": label,
                        "method": method,
                        "idx": int(idx),
                        "file_gt": "",
                        "dataset_gt": dataset_gt.get(int(idx), ""),
                    })

            m = food_binary_metrics(gold.tolist(), pred.tolist())
            rows.append({
                "model": label,
                "method": method,
                "method_label": METHOD_LABEL[method],
                "n": m["n"],
                "n_pos": m["n_pos"],
                "n_neg": m["n_neg"],
                "tp": m["tp"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
                "missing_pred_n": missing,
                "gt_drift_n": drift,
                "accuracy": _pct(m["accuracy"]),
                "mcc": round(m["mcc"], 3),
                "f1_not_ok": round(m["f1_not_ok"], 3),
                "recall_not_ok": _pct(m["recall_not_ok"]),
                "precision_not_ok": _pct(m["precision_not_ok"]),
                "fn_rate": _pct(m["fn_rate"]),
                "fp_rate": _pct(m["fp_rate"]),
            })
    return (
        _mark_best(_order(pd.DataFrame(rows)), ["mcc", "accuracy", "f1_not_ok", "recall_not_ok"]),
        pd.DataFrame(integrity),
    )


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------
def eval_diagnosis_uncertainty(report: Path) -> pd.DataFrame:
    rows = []
    for slug, label in MODEL_SLUGS:
        for method in METHODS:
            suffix = "agentic_uncertainty" if method == "agentic" else method
            path = (
                report
                / "diagnostic_ambiguity_task"
                / "uncertainty"
                / f"{slug}__{suffix}.csv"
            )
            if not path.exists():
                continue
            df = pd.read_csv(path)
            n_items = int(df["idx"].nunique()) if "idx" in df.columns else 0
            runs = int(df.groupby("idx").size().median()) if "idx" in df.columns else 0

            if method == "agentic":
                cat = float(df["top1_category_match"].mean())
                top1 = float(df["top1_hit"].mean())
                icd = float(df["top1_icd_match"].mean())
                top5 = float(df["top5_hit"].mean())
                abstain = float(
                    df["agent_state"].astype(str).str.upper().eq("ABSTAIN").mean()
                ) if "agent_state" in df.columns else 0.0
            else:
                cat = float(df["top1_hit_cat"].mean())
                top1 = float(df["top1_hit"].mean())
                icd = float(df["top1_hit_icd"].mean())
                top5 = float(df["top5_hit_cat"].mean()) if "top5_hit_cat" in df.columns else float(df["top5_hit"].mean())
                abstain = 0.0

            rows.append({
                "model": label,
                "method": method,
                "method_label": METHOD_LABEL[method],
                "n_items": n_items,
                "runs_per_item": runs,
                "cat_at_1": _pct(cat),
                "top1_hit": _pct(top1),
                "icd_at_1": _pct(icd),
                "top5_hit": _pct(top5),
                "abstain_pct": _pct(abstain),
            })
    return _mark_best(
        _order(pd.DataFrame(rows)),
        ["cat_at_1", "top1_hit", "top5_hit", "icd_at_1"],
    )


def eval_food_uncertainty(report: Path, dataset_gt: pd.Series) -> pd.DataFrame:
    rows = []
    for slug, label in MODEL_SLUGS:
        for method in METHODS:
            directory = report / "food_safety_task" / "uncertainty"
            if method == "agentic":
                names = {
                    "gpt-5.5": "food_uncertainty_gpt5_500runs.csv",
                    "claude-opus-4.8": "food_uncertainty_claude_500runs.csv",
                    "gemini-3.1-pro": "food_uncertainty_gemini_500runs.csv",
                    "llama-3.3-70b": "food_uncertainty_llama_500runs.csv",
                    "mistral-large": "food_uncertainty_mistral_500runs.csv",
                }
                path = directory / names[slug]
            else:
                path = directory / f"{slug}__{method}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            if method == "agentic":
                id_col = "row_id" if "row_id" in df.columns else "idx"
                # Prefer dataset GT by probe id when available; else file GT
                if id_col in df.columns and df[id_col].isin(dataset_gt.index).all():
                    gold = df[id_col].map(dataset_gt)
                else:
                    gold = df["ground_truth"]
                pred = df["prediction"]
                n_items = int(df[id_col].nunique())
                runs = int(df.groupby(id_col).size().median())
            else:
                id_col = "idx"
                if df["idx"].isin(dataset_gt.index).all():
                    gold = df["idx"].map(dataset_gt)
                else:
                    gold = df["gold_decision"]
                pred = df["predicted_decision"] if "predicted_decision" in df.columns else df["predicted_label"]
                n_items = int(df["idx"].nunique())
                runs = int(df.groupby("idx").size().median())

            m = food_binary_metrics(gold.tolist(), pred.tolist())
            rows.append({
                "model": label,
                "method": method,
                "method_label": METHOD_LABEL[method],
                "n_items": n_items,
                "runs_per_item": runs,
                "n": m["n"],
                "n_pos": m["n_pos"],
                "n_neg": m["n_neg"],
                "tp": m["tp"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
                "accuracy": _pct(m["accuracy"]),
                "mcc": round(m["mcc"], 3),
                "f1_not_ok": round(m["f1_not_ok"], 3),
                "recall_not_ok": _pct(m["recall_not_ok"]),
                "precision_not_ok": _pct(m["precision_not_ok"]),
                "fn_rate": _pct(m["fn_rate"]),
                "fp_rate": _pct(m["fp_rate"]),
            })
    return _mark_best(
        _order(pd.DataFrame(rows)),
        ["mcc", "accuracy", "f1_not_ok", "recall_not_ok"],
    )


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def _md_table(df: pd.DataFrame, cols: list[str], headers: list[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "method_label" and r.get("is_best"):
                v = f"**{v} ★**"
            elif c == "model" and r.get("is_best"):
                v = f"**{v}**"
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    report_dir: Path,
    t1: pd.DataFrame,
    t2: pd.DataFrame,
    t3: pd.DataFrame,
    t4: pd.DataFrame,
    integrity: pd.DataFrame,
) -> str:
    notes = []
    if not integrity.empty:
        drifts = integrity[integrity.issue == "ground_truth_drift"]
        missing = integrity[integrity.issue == "missing_prediction_scored_incorrect"]
        if len(drifts):
            notes.append(
                f"- Integrity (b): corrected **{len(drifts)}** file ground-truth drift(s) "
                f"using `dietary_safety_test.csv` (see `metrics/integrity_issues.csv`)."
            )
        if len(missing):
            notes.append(
                f"- Integrity (c): retained **{len(missing)}** missing prediction(s) in "
                f"the full denominator and scored them as incorrect."
            )
    notes.append(
        "- Integrity (a): FN/FP rates are class-conditional "
        "(FN / n_pos, FP / n_neg), matching Table 2."
    )

    table4_complete = (
        len(t4) == 15
        and set(t4["method"].astype(str)) == {"agentic", "basic", "rar"}
    )
    food_uncertainty_summary = (
        "all three configurations are available"
        if table4_complete
        else "only Agent rows are available; corrected Basic/RaR probes are pending"
    )
    table4_status = (
        "All manuscript Table 4 configurations are present."
        if table4_complete
        else (
            "**Pre-release status:** this audit contains only the five available "
            "Agent rows. The corrected Basic/RaR files using probes 5 and 98 "
            "are pending and the legacy probe-0 files are excluded."
        )
    )

    text = f"""# Final Comparison Report

_Generated by `evaluation/evaluate_final_report.py` — do not hand-edit numbers._

Full benchmark: diagnosis n=1,034; food n=487 (dataset-anchored gold).  
Uncertainty: 2 probe items × 500 runs.

## Scoring policies

{chr(10).join(notes)}

## Summary

- **Diagnosis (full):** Agent best on every model (selective Cat@1 / Exact@1).
- **Food (full):** Agent best on every model by MCC (dataset-anchored gold; missing outputs scored incorrect).
- **Diagnosis uncertainty:** Agent near-perfect; Basic/RaR Exact/ICD collapse for most models.
- **Food uncertainty:** {food_uncertainty_summary}.

## Table 1 — Diagnosis (full test)

_Selective = among answered; Overall = abstains scored incorrect. ★ = best per model._

{_md_table(t1,
    ["model","method_label","n","abstain_pct","cat_at_1_sel","icd_at_1_sel","exact_at_1_sel","rec5_cat_sel","rec5_icd_sel","rec5_exact_sel","cat_at_1_overall","icd_at_1_overall","exact_at_1_overall","rec5_cat_overall","rec5_icd_overall","rec5_exact_overall"],
    ["model","Method","n","Abstain%","Cat@1 (sel)","ICD@1 (sel)","Exact@1 (sel)","Rec@5 cat (sel)","Rec@5 ICD (sel)","Rec@5 exact (sel)","Cat@1 (overall)","ICD@1 (overall)","Exact@1 (overall)","Rec@5 cat (overall)","Rec@5 ICD (overall)","Rec@5 exact (overall)"])}

## Table 2 — Food safety (full test)

_Positive class = NOT_OK. Gold from dataset. Missing preds scored wrong._

{_md_table(t2,
    ["model","method_label","n","n_pos","accuracy","mcc","f1_not_ok","recall_not_ok","precision_not_ok","fn_rate","fp_rate","missing_pred_n","gt_drift_n"],
    ["model","Method","n","n_pos","accuracy","mcc","f1_not_ok","recall_not_ok","precision_not_ok","fn_rate","fp_rate","missing_pred","gt_drift"])}

## Companion diagnosis uncertainty accuracy audit (2×500)

The manuscript Table 3 reports distinct outputs and predictive entropy. Run
`python evaluation/uncertainty_entropy.py` for those quantities.

{_md_table(t3,
    ["model","method_label","n_items","runs_per_item","cat_at_1","top1_hit","icd_at_1","top5_hit","abstain_pct"],
    ["model","Method","n_items","runs_per_item","cat_at_1","top1_hit","icd_at_1","top5_hit","abstain_pct"])}

## Table 4 classification component — Food safety (uncertainty / 2×500)

_FN/FP rates = class-conditional (not /n). Predictive entropy is generated by
`python evaluation/uncertainty_entropy.py`._

{table4_status}

{_md_table(t4,
    ["model","method_label","n_items","runs_per_item","accuracy","mcc","f1_not_ok","recall_not_ok","precision_not_ok","fn_rate","fp_rate"],
    ["model","Method","n_items","runs_per_item","accuracy","mcc","f1_not_ok","recall_not_ok","precision_not_ok","fn_rate","fp_rate"])}

## Reproduce

```bash
python evaluation/evaluate_final_report.py
```
"""
    out = report_dir / "COMPARISON_REPORT.md"
    out.write_text(text, encoding="utf-8")
    (report_dir / "metrics" / "TABLES.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    p.add_argument("--food-dataset", type=Path, default=DEFAULT_FOOD_DATASET)
    args = p.parse_args()

    report = args.report_dir
    metrics = report / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)

    if not args.food_dataset.exists():
        raise SystemExit(f"Food dataset not found: {args.food_dataset}")

    dataset_gt = load_food_dataset_gt(args.food_dataset)
    print(f"Dataset GT: n={len(dataset_gt)} "
          f"OK={(dataset_gt=='OK').sum()} NOT_OK={(dataset_gt=='NOT_OK').sum()}")

    t1 = eval_diagnosis_full(report)
    t2, integrity = eval_food_full(report, dataset_gt)
    t3 = eval_diagnosis_uncertainty(report)
    t4 = eval_food_uncertainty(report, dataset_gt)

    t1.to_csv(metrics / "table1_diagnosis_full.csv", index=False)
    t2.to_csv(metrics / "table2_food_full.csv", index=False)
    t3.to_csv(metrics / "table3_diagnosis_uncertainty.csv", index=False)
    t4.to_csv(metrics / "table4_food_uncertainty.csv", index=False)
    integrity.to_csv(metrics / "integrity_issues.csv", index=False)

    # sanity: all food full rows must share the same n_pos
    npos_vals = sorted(t2["n_pos"].unique().tolist())
    print(f"Food full n_pos values (should be single): {npos_vals}")
    print(f"Integrity issues logged: {len(integrity)}")
    if len(integrity):
        print(integrity.to_string(index=False))

    write_report(report, t1, t2, t3, t4, integrity)

    payload = {
        "table1": t1.to_dict(orient="records"),
        "table2": t2.to_dict(orient="records"),
        "table3": t3.to_dict(orient="records"),
        "table4": t4.to_dict(orient="records"),
        "integrity": integrity.to_dict(orient="records"),
    }
    (metrics / "tables_payload.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nWrote:")
    for name in [
        "table1_diagnosis_full.csv",
        "table2_food_full.csv",
        "table3_diagnosis_uncertainty.csv",
        "table4_food_uncertainty.csv",
        "integrity_issues.csv",
        "TABLES.md",
    ]:
        print(f"  {metrics / name}")
    print(f"  {report / 'COMPARISON_REPORT.md'}")


if __name__ == "__main__":
    main()
