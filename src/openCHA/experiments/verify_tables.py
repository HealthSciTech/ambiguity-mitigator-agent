"""Recompute every released table cell from its row-level CSV source."""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path


THIS = Path(__file__).resolve()
REPO_ROOT = THIS.parents[3]
if __package__:
    from .evaluate_release import (
        diagnosis_metrics,
        food_label,
        food_metrics,
        normalized,
        stored_bool,
    )
else:
    sys.path.insert(0, str(THIS.parent))
    from evaluate_release import (
        diagnosis_metrics,
        food_label,
        food_metrics,
        normalized,
        stored_bool,
    )


MODEL_NAMES = {
    "GPT-5.5": "gpt-5.5",
    "Claude Opus 4.8": "claude-opus-4.8",
    "Gemini 3.1 Pro": "gemini-3.1-pro",
    "LLaMA 3.3 70B": "llama-3.3-70b",
    "Mistral Large": "mistral-large",
}
METHOD_NAMES = {"Agent": "agentic", "Basic": "basic", "RaR": "rar"}
FOOD_AGENT_FILES = {
    "gpt-5.5": "food_uncertainty_gpt5_500runs.csv",
    "claude-opus-4.8": "food_uncertainty_claude_500runs.csv",
    "gemini-3.1-pro": "food_uncertainty_gemini_500runs.csv",
    "llama-3.3-70b": "food_uncertainty_llama_500runs.csv",
    "mistral-large": "food_uncertainty_mistral_500runs.csv",
}


def clean(value: str) -> str:
    return value.replace("**", "").replace("★", "").strip()


def table_rows(markdown: str, start: str, end: str | None) -> list[list[str]]:
    block = markdown.split(start, 1)[1]
    if end:
        block = block.split(end, 1)[0]
    rows = []
    for line in block.splitlines():
        if not line.startswith("|"):
            continue
        cells = [clean(cell) for cell in line.strip().strip("|").split("|")]
        if cells[0] == "model" or all(re.fullmatch(r"-+", cell) for cell in cells):
            continue
        rows.append(cells)
    return rows


def same_number(actual: str, expected: object) -> bool:
    try:
        return math.isclose(float(actual), float(expected), abs_tol=0.0001)
    except (TypeError, ValueError):
        return actual == str(expected)


def compare(
    errors: list[str], table: str, identity: str,
    columns: list[str], actual: list[str], expected: list[object],
) -> None:
    if len(actual) != len(expected):
        errors.append(
            f"{table} {identity}: {len(actual)} displayed values; "
            f"expected {len(expected)}"
        )
        return
    for column, shown, wanted in zip(columns, actual, expected):
        if not same_number(shown, wanted):
            errors.append(
                f"{table} {identity} {column}: "
                f"table={shown}, recomputed={wanted}"
            )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def food_uncertainty_metrics(path: Path) -> dict[str, object]:
    rows = read_rows(path)
    ground_key = "ground_truth" if "ground_truth" in rows[0] else "gold_decision"
    prediction_key = "prediction" if "prediction" in rows[0] else "predicted_decision"
    valid = [
        row for row in rows
        if food_label(row.get(ground_key)) in {"ok", "not_ok"}
        and food_label(row.get(prediction_key)) in {"ok", "not_ok"}
    ]
    tp = sum(
        food_label(row[ground_key]) == "not_ok"
        and food_label(row[prediction_key]) == "not_ok"
        for row in valid
    )
    tn = sum(
        food_label(row[ground_key]) == "ok"
        and food_label(row[prediction_key]) == "ok"
        for row in valid
    )
    fp = sum(
        food_label(row[ground_key]) == "ok"
        and food_label(row[prediction_key]) == "not_ok"
        for row in valid
    )
    fn = sum(
        food_label(row[ground_key]) == "not_ok"
        and food_label(row[prediction_key]) == "ok"
        for row in valid
    )
    n = len(valid)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    item_key = "row_id" if "row_id" in rows[0] else "idx"
    run_counts: dict[str, set[str]] = {}
    for row in rows:
        run_counts.setdefault(row[item_key], set()).add(row["run_idx"])
    return {
        "n_items": len(run_counts),
        "runs_per_item": min(map(len, run_counts.values())),
        "accuracy": (tp + tn) / n,
        "mcc": mcc,
        "f1": f1,
        "recall": recall,
        "precision": precision,
        "fn_rate": fn / (tp + fn) if tp + fn else 0.0,
        "fp_rate": fp / (tn + fp) if tn + fp else 0.0,
    }


def verify(repo_root: Path = REPO_ROOT) -> None:
    markdown = (repo_root / "TABLES_FINAL.md").read_text(encoding="utf-8")
    errors: list[str] = []

    columns_1 = [
        "n", "Abstain%", "Cat@1(sel)", "Exact@1(sel)", "ICD@1(sel)",
        "Rec@5 exact(sel)", "Rec@5 cat(sel)", "Rec@5 icd(sel)",
        "Exact@1(overall)", "Cat@1(overall)", "ICD@1(overall)",
    ]
    for row in table_rows(markdown, "## Table 1", "## Table 2"):
        model = MODEL_NAMES[row[0]]
        method = METHOD_NAMES[row[1]]
        metrics = diagnosis_metrics(
            repo_root / "results" / "release_v1" / "diagnostic_ambiguity_task"
            / f"{model}__{method}.csv"
        )
        expected = [
            metrics["n_total"], f"{100 * metrics['abstain_pct']:.1f}",
            f"{100 * metrics['cat_at_1_selective']:.1f}",
            f"{100 * metrics['exact_at_1_selective']:.1f}",
            f"{100 * metrics['icd_at_1_selective']:.1f}",
            f"{100 * metrics['recall_at_5_exact_selective']:.1f}",
            f"{100 * metrics['recall_at_5_category_selective']:.1f}",
            f"{100 * metrics['recall_at_5_icd_selective']:.1f}",
            f"{100 * metrics['exact_at_1_overall']:.1f}",
            f"{100 * metrics['cat_at_1_overall']:.1f}",
            f"{100 * metrics['icd_at_1_overall']:.1f}",
        ]
        compare(errors, "Table 1", f"{model}/{method}", columns_1, row[2:], expected)

    columns_2 = [
        "n", "accuracy", "mcc", "f1", "recall", "precision", "fn_rate", "fp_rate",
    ]
    for row in table_rows(markdown, "## Table 2", "## Table 3"):
        model = MODEL_NAMES[row[0]]
        method = METHOD_NAMES[row[1]]
        metrics = food_metrics(
            repo_root / "results" / "release_v1" / "food_safety_task"
            / f"{model}__{method}.csv"
        )
        expected = [
            metrics["n_scored"], f"{100 * metrics['accuracy']:.1f}",
            f"{metrics['mcc']:.3f}", f"{metrics['f1_not_ok']:.3f}",
            f"{100 * metrics['recall_not_ok']:.1f}",
            f"{100 * metrics['precision_not_ok']:.1f}",
            f"{100 * metrics['fn_rate']:.1f}", f"{100 * metrics['fp_rate']:.1f}",
        ]
        compare(errors, "Table 2", f"{model}/{method}", columns_2, row[2:], expected)

    rows_3 = table_rows(markdown, "## Table 3", "## Table 4")
    if len(rows_3) != 5 or any(clean(row[1]) != "Agent" for row in rows_3):
        errors.append("Table 3 must contain exactly five released Agent rows.")
    columns_3 = [
        "n_items", "runs_per_item", "cat_at_1", "top1_hit", "icd_at_1",
        "top5_hit", "abstain_pct",
    ]
    for row in rows_3:
        model = MODEL_NAMES[row[0]]
        rows = read_rows(
            repo_root / "results" / "release_v1" / "diagnostic_ambiguity_task"
            / "uncertainty" / f"{model}__agentic_uncertainty.csv"
        )
        items = {item["idx"] for item in rows}
        runs = {item["run_idx"] for item in rows}
        expected = [
            len(items), len(runs),
            f"{100 * sum(stored_bool(item['top1_category_match']) for item in rows) / len(rows):.1f}",
            f"{100 * sum(stored_bool(item['top1_hit']) for item in rows) / len(rows):.1f}",
            f"{100 * sum(stored_bool(item['top1_icd_match']) for item in rows) / len(rows):.1f}",
            f"{100 * sum(stored_bool(item['top5_hit']) for item in rows) / len(rows):.1f}",
            f"{100 * sum(normalized(item.get('agent_state')) == 'abstain' for item in rows) / len(rows):.1f}",
        ]
        compare(errors, "Table 3", f"{model}/agentic", columns_3, row[2:], expected)

    columns_4 = [
        "n_items", "runs_per_item", "accuracy", "mcc", "f1", "recall",
        "precision", "fn_rate", "fp_rate",
    ]
    uncertainty_dir = repo_root / "results" / "release_v1" / "food_safety_task" / "uncertainty"
    for row in table_rows(markdown, "## Table 4", None):
        model = MODEL_NAMES[row[0]]
        method = METHOD_NAMES[row[1]]
        filename = (
            FOOD_AGENT_FILES[model] if method == "agentic"
            else f"{model}__{method}.csv"
        )
        metrics = food_uncertainty_metrics(uncertainty_dir / filename)
        expected = [
            metrics["n_items"], metrics["runs_per_item"],
            f"{100 * metrics['accuracy']:.1f}", f"{metrics['mcc']:.3f}",
            f"{metrics['f1']:.3f}", f"{100 * metrics['recall']:.1f}",
            f"{100 * metrics['precision']:.1f}",
            f"{100 * metrics['fn_rate']:.1f}", f"{100 * metrics['fp_rate']:.1f}",
        ]
        compare(errors, "Table 4", f"{model}/{method}", columns_4, row[2:], expected)

    if errors:
        raise ValueError("Table verification failed:\n- " + "\n- ".join(errors))
    print("PASS: all four tables match their released row-level CSV sources.")


if __name__ == "__main__":
    verify()
