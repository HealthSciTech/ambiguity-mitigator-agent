"""Clean and evaluate the known-context food-safety run.

The food task is binary (OK / NOT_OK), so diagnosis-ranking metrics such as
Cat@1, Exact@1, ICD@1 and Recall@5 do not apply.

Outputs:
  clean_rows.csv          standardized row-level results
  metrics_summary.csv     full-test binary and abstention metrics
  metrics_by_state.csv    metrics for ANSWER / PARTIAL / ABSTAIN
  metrics_by_condition.csv
  errors.csv              false positives and false negatives
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


THIS = Path(__file__).resolve()
REPO_ROOT = THIS.parents[5]
DEFAULT_INPUT_DIR = (
    REPO_ROOT / "results" / "working" / "food_known_context"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "results" / "working" / "food_known_context" / "clean"
)


def normalize_label(value: object) -> str:
    if pd.isna(value) or not str(value).strip():
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"okay", "ok"}:
        return "OK"
    if text in {"not_okay", "not_ok"}:
        return "NOT_OK"
    raise ValueError(f"Unrecognized food decision: {value!r}")


def confusion(df: pd.DataFrame) -> tuple[int, int, int, int]:
    gt = df["ground_truth"]
    pred = df["prediction_top1"]
    tp = int(((pred == "NOT_OK") & (gt == "NOT_OK")).sum())
    tn = int(((pred == "OK") & (gt == "OK")).sum())
    fp = int(((pred == "NOT_OK") & (gt == "OK")).sum())
    fn = int(((pred == "OK") & (gt == "NOT_OK")).sum())
    return tp, tn, fp, fn


def metric_row(df: pd.DataFrame, label: str) -> dict[str, object]:
    tp, tn, fp, fn = confusion(df)
    n = len(df)
    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fn_rate = fn / (tp + fn) if tp + fn else 0.0
    fp_rate = fp / (tn + fp) if tn + fp else 0.0
    denominator = math.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    mcc = ((tp * tn) - (fp * fn)) / denominator if denominator else 0.0
    return {
        "group": label,
        "n": n,
        "accuracy": accuracy,
        "mcc": mcc,
        "f1_not_ok": f1,
        "recall_not_ok": recall,
        "precision_not_ok": precision,
        "fn_rate": fn_rate,
        "fp_rate": fp_rate,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def build(input_csv: Path, output_dir: Path) -> dict[str, object]:
    raw = pd.read_csv(input_csv)
    required = {
        "row_id", "ground_truth", "prediction", "agent_state",
        "ambiguous_query", "patient_context",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    clean = pd.DataFrame()
    clean["idx"] = raw["row_id"]
    clean["method"] = "agentic_known_context"
    clean["final_model"] = raw.get(
        "provider_returned_model_id",
        raw.get("requested_model_id", raw.get("final_model", "")),
    )
    clean["provider"] = raw.get("provider", "")
    clean["requested_model_id"] = raw.get("requested_model_id", "")
    clean["provider_returned_model_id"] = raw.get(
        "provider_returned_model_id", ""
    )
    clean["runner_version"] = raw.get("runner_version", "")
    clean["prompt_sha256"] = raw.get("prompt_sha256", "")
    clean["stage_a_sha256"] = raw.get("stage_a_sha256", "")
    clean["ambiguous_query"] = raw["ambiguous_query"]
    clean["patient_context"] = raw["patient_context"]
    clean["conversation"] = raw.get("query", raw["ambiguous_query"])
    clean["ground_truth"] = raw["ground_truth"].map(normalize_label)
    clean["prediction_top1"] = raw["prediction"].map(normalize_label)
    clean["top1_exact_match"] = (
        clean["ground_truth"] == clean["prediction_top1"]
    )
    clean["agent_state"] = raw["agent_state"].astype(str).str.upper()
    clean["internal_abstain"] = clean["agent_state"].eq("ABSTAIN")
    clean["abstain_penalized_correct"] = (
        clean["top1_exact_match"] & ~clean["internal_abstain"]
    )
    clean["confidence"] = raw.get("confidence", "")
    clean["symbolic_decision"] = raw.get("symbolic_decision", "")
    clean["stop_reason"] = raw.get("stop_reason", "")
    clean["needs_clarification"] = raw.get("needs_clarification", False)
    clean["clarification_question"] = raw.get("clarification_question", "")
    clean["food_phrase"] = raw.get("food_phrase", "")
    clean["food_properties"] = raw.get("food_properties", "[]")
    clean["risky_evidence"] = raw.get("risky_evidence", "[]")
    clean["safe_evidence"] = raw.get("safe_evidence", "[]")
    clean["reasoning"] = raw.get("reasoning", "")
    clean["used_fallback"] = raw.get("used_fallback", False)
    clean["invalid_response"] = raw.get("invalid_response", False)
    clean["api_error"] = raw.get("api_error", "")
    clean["raw_llm_output"] = raw.get("raw_llm_output", "")

    tp = (
        (clean["prediction_top1"] == "NOT_OK")
        & (clean["ground_truth"] == "NOT_OK")
    )
    tn = (
        (clean["prediction_top1"] == "OK")
        & (clean["ground_truth"] == "OK")
    )
    fp = (
        (clean["prediction_top1"] == "NOT_OK")
        & (clean["ground_truth"] == "OK")
    )
    fn = (
        (clean["prediction_top1"] == "OK")
        & (clean["ground_truth"] == "NOT_OK")
    )
    clean["tp"] = tp.astype(int)
    clean["tn"] = tn.astype(int)
    clean["fp"] = fp.astype(int)
    clean["fn"] = fn.astype(int)

    output_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_dir / "clean_rows.csv", index=False)

    scored = clean[clean["prediction_top1"].isin({"OK", "NOT_OK"})].copy()
    summary = metric_row(scored, "scored_rows")
    n = len(clean)
    summary["n_total"] = n
    summary["n_scored"] = len(scored)
    summary["missing_prediction_n"] = n - len(scored)
    internal_abstain = clean["internal_abstain"]
    summary["abstain_n"] = int(internal_abstain.sum())
    summary["abstain_pct"] = internal_abstain.mean() if n else 0.0
    summary["abstain_penalized_accuracy"] = (
        clean["abstain_penalized_correct"].sum() / n if n else 0.0
    )
    answered = scored[~scored["internal_abstain"]]
    summary["selective_accuracy"] = (
        answered["top1_exact_match"].mean() if len(answered) else 0.0
    )
    pd.DataFrame([summary]).to_csv(
        output_dir / "metrics_summary.csv", index=False
    )

    by_state = [
        metric_row(group, str(state))
        for state, group in scored.groupby("agent_state", dropna=False)
    ]
    pd.DataFrame(by_state).to_csv(
        output_dir / "metrics_by_state.csv", index=False
    )

    by_condition = [
        metric_row(group, str(condition))
        for condition, group in scored.groupby("patient_context", dropna=False)
    ]
    by_condition_df = pd.DataFrame(by_condition)
    if not by_condition_df.empty:
        by_condition_df = by_condition_df.sort_values(
            ["n", "group"], ascending=[False, True]
        )
    by_condition_df.to_csv(
        output_dir / "metrics_by_condition.csv", index=False
    )

    scored[~scored["top1_exact_match"]].to_csv(
        output_dir / "errors.csv", index=False
    )
    clean[~clean["prediction_top1"].isin({"OK", "NOT_OK"})].to_csv(
        output_dir / "missing_predictions.csv", index=False
    )

    print(pd.DataFrame([summary]).to_string(index=False))
    print(f"Wrote cleaned outputs to: {output_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Clean one final-model CSV instead of all files in --input-dir.",
    )
    parser.add_argument(
        "--input-dir", type=Path, default=DEFAULT_INPUT_DIR
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    inputs = (
        [args.input]
        if args.input is not None
        else sorted(args.input_dir.glob("*__known_context.csv"))
    )
    if not inputs:
        raise FileNotFoundError(
            f"No *__known_context.csv files found in {args.input_dir}"
        )
    summaries = []
    for input_csv in inputs:
        model_output = args.output_dir / input_csv.stem
        summary = build(input_csv, model_output)
        summaries.append({"source_file": input_csv.name, **summary})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(
        args.output_dir / "metrics_all_models.csv", index=False
    )


if __name__ == "__main__":
    main()
