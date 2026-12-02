"""Offline evaluation and integrity audit for frozen release CSV files.

This script never calls an LLM or Neo4j and never edits model predictions.
It recomputes metrics from row-level labels using consistent definitions:

- diagnosis Exact@1/Recall@5: case-insensitive, whitespace-trimmed name match;
- diagnosis selective metrics: rows whose agent_state is not ABSTAIN;
- diagnosis overall metrics: every row, with ABSTAIN scored incorrect;
- food positive class: NOT_OK for TP/FP/FN/TN, F1, precision, and recall.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Tuple


DIAG_COLUMNS = [
    "task", "model", "method", "n_total", "n_answered", "abstain_n",
    "abstain_pct", "cat_at_1_selective", "exact_at_1_selective",
    "icd_at_1_selective", "recall_at_5_exact_selective",
    "recall_at_5_category_selective", "recall_at_5_icd_selective",
    "exact_at_1_overall", "cat_at_1_overall", "icd_at_1_overall",
    "recall_at_5_exact_overall", "recall_at_5_category_overall",
    "recall_at_5_icd_overall", "stored_exact_disagreement_n",
    "stored_top5_exact_disagreement_n",
]

FOOD_COLUMNS = [
    "task", "model", "method", "n_total", "n_scored",
    "missing_prediction_n", "internal_abstain_n", "internal_abstain_pct",
    "selective_accuracy", "abstain_penalized_accuracy",
    "accuracy", "mcc", "f1_not_ok",
    "recall_not_ok", "precision_not_ok", "fn_rate", "fp_rate",
    "tp", "tn", "fp", "fn", "stored_confusion_disagreement_n",
]


def normalized(value: object) -> str:
    return str(value or "").strip().casefold()


def food_label(value: object) -> str:
    """Normalize the two food-result label spellings used in this repo."""
    value_norm = normalized(value).replace("-", "_").replace(" ", "_")
    return {
        "okay": "ok",
        "ok": "ok",
        "not_okay": "not_ok",
        "not_ok": "not_ok",
    }.get(value_norm, value_norm)


def stored_bool(value: object) -> bool:
    return normalized(value) in {"1", "1.0", "true", "yes"}


def same(left: object, right: object) -> bool:
    left_norm = normalized(left)
    return bool(left_norm) and left_norm == normalized(right)


def mean(flags: Iterable[bool], denominator: int) -> float:
    return sum(bool(flag) for flag in flags) / denominator if denominator else 0.0


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def identity(path: Path) -> Tuple[str, str]:
    stem = path.stem
    model, method = stem.split("__", 1)
    return model, method


def diagnosis_metrics(path: Path) -> Dict[str, object]:
    rows = read_rows(path)
    model, method = identity(path)
    is_agent = method.startswith("agentic")
    answered = [
        not (is_agent and normalized(row.get("agent_state")) == "abstain")
        for row in rows
    ]

    exact_1 = [
        answer and same(row.get("prediction_top1"), row.get("ground_truth"))
        for answer, row in zip(answered, rows)
    ]
    cat_1 = [
        answer and same(
            row.get("prediction_top1_category"), row.get("gt_category")
        )
        for answer, row in zip(answered, rows)
    ]
    icd_1 = [
        answer and same(row.get("prediction_top1_icd10"), row.get("gt_icd10"))
        for answer, row in zip(answered, rows)
    ]

    recall_5_exact: List[bool] = []
    recall_5_cat: List[bool] = []
    recall_5_icd: List[bool] = []
    for answer, row in zip(answered, rows):
        gold = row.get("ground_truth")
        gold_cat = row.get("gt_category")
        gold_icd = row.get("gt_icd10")
        recall_5_exact.append(
            answer and any(
                same(row.get(f"prediction_top5_{index}"), gold)
                for index in range(1, 6)
            )
        )
        recall_5_cat.append(
            answer and any(
                same(
                    row.get(f"prediction_top5_{index}_category"), gold_cat
                )
                for index in range(1, 6)
            )
        )
        recall_5_icd.append(
            answer and any(
                same(row.get(f"prediction_top5_{index}_icd10"), gold_icd)
                for index in range(1, 6)
            )
        )

    n_total = len(rows)
    n_answered = sum(answered)
    answered_indices = [index for index, flag in enumerate(answered) if flag]

    def selective(values: List[bool]) -> float:
        return mean((values[index] for index in answered_indices), n_answered)

    disagreement = sum(
        stored_bool(row.get("top1_exact_match"))
        != same(row.get("prediction_top1"), row.get("ground_truth"))
        for row in rows
    )
    top5_disagreement = sum(
        stored_bool(row.get("top5_exact_match"))
        != any(
            same(
                row.get(f"prediction_top5_{index}"),
                row.get("ground_truth"),
            )
            for index in range(1, 6)
        )
        for row in rows
    )

    return {
        "task": "diagnostic_ambiguity",
        "model": model,
        "method": method,
        "n_total": n_total,
        "n_answered": n_answered,
        "abstain_n": n_total - n_answered,
        "abstain_pct": (n_total - n_answered) / n_total if n_total else 0.0,
        "cat_at_1_selective": selective(cat_1),
        "exact_at_1_selective": selective(exact_1),
        "icd_at_1_selective": selective(icd_1),
        "recall_at_5_exact_selective": selective(recall_5_exact),
        "recall_at_5_category_selective": selective(recall_5_cat),
        "recall_at_5_icd_selective": selective(recall_5_icd),
        "exact_at_1_overall": mean(exact_1, n_total),
        "cat_at_1_overall": mean(cat_1, n_total),
        "icd_at_1_overall": mean(icd_1, n_total),
        "recall_at_5_exact_overall": mean(recall_5_exact, n_total),
        "recall_at_5_category_overall": mean(recall_5_cat, n_total),
        "recall_at_5_icd_overall": mean(recall_5_icd, n_total),
        "stored_exact_disagreement_n": disagreement,
        "stored_top5_exact_disagreement_n": top5_disagreement,
    }


def food_metrics(path: Path) -> Dict[str, object]:
    rows = read_rows(path)
    model, method = identity(path)
    prediction_key = (
        "prediction_top1"
        if rows and "prediction_top1" in rows[0]
        else "prediction"
    )
    valid = [
        row for row in rows
        if food_label(row.get("ground_truth")) in {"ok", "not_ok"}
        and food_label(row.get(prediction_key)) in {"ok", "not_ok"}
    ]

    tp = sum(
        food_label(row["ground_truth"]) == "not_ok"
        and food_label(row[prediction_key]) == "not_ok"
        for row in valid
    )
    tn = sum(
        food_label(row["ground_truth"]) == "ok"
        and food_label(row[prediction_key]) == "ok"
        for row in valid
    )
    fp = sum(
        food_label(row["ground_truth"]) == "ok"
        and food_label(row[prediction_key]) == "not_ok"
        for row in valid
    )
    fn = sum(
        food_label(row["ground_truth"]) == "not_ok"
        and food_label(row[prediction_key]) == "ok"
        for row in valid
    )

    n = len(valid)
    accuracy = (tp + tn) / n if n else 0.0
    is_agent = method.startswith("agentic")
    internal_abstain = [
        is_agent and normalized(row.get("agent_state")) == "abstain"
        for row in valid
    ]
    internal_abstain_n = sum(internal_abstain)
    non_abstain_correct = [
        not abstain
        and food_label(row.get("ground_truth"))
        == food_label(row.get(prediction_key))
        for row, abstain in zip(valid, internal_abstain)
    ]
    non_abstain_n = n - internal_abstain_n
    selective_accuracy = (
        sum(non_abstain_correct) / non_abstain_n if non_abstain_n else 0.0
    )
    abstain_penalized_accuracy = (
        sum(non_abstain_correct) / len(rows) if rows else 0.0
    )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    denominator = math.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    mcc = ((tp * tn) - (fp * fn)) / denominator if denominator else 0.0

    has_stored_confusion = bool(
        valid and {"tp", "tn", "fp", "fn"}.issubset(valid[0])
    )
    disagreement = 0
    for row in valid if has_stored_confusion else []:
        expected = {
            "tp": int(
                food_label(row["ground_truth"]) == "not_ok"
                and food_label(row[prediction_key]) == "not_ok"
            ),
            "tn": int(
                food_label(row["ground_truth"]) == "ok"
                and food_label(row[prediction_key]) == "ok"
            ),
            "fp": int(
                food_label(row["ground_truth"]) == "ok"
                and food_label(row[prediction_key]) == "not_ok"
            ),
            "fn": int(
                food_label(row["ground_truth"]) == "not_ok"
                and food_label(row[prediction_key]) == "ok"
            ),
        }
        disagreement += any(
            str(row.get(key, "")).strip()
            not in {str(value), f"{value}.0"}
            for key, value in expected.items()
        )

    return {
        "task": "food_safety",
        "model": model,
        "method": method,
        "n_total": len(rows),
        "n_scored": n,
        "missing_prediction_n": len(rows) - n,
        "internal_abstain_n": internal_abstain_n,
        "internal_abstain_pct": (
            internal_abstain_n / len(rows) if rows else 0.0
        ),
        "selective_accuracy": selective_accuracy,
        "abstain_penalized_accuracy": abstain_penalized_accuracy,
        "accuracy": accuracy,
        "mcc": mcc,
        "f1_not_ok": f1,
        "recall_not_ok": recall,
        "precision_not_ok": precision,
        "fn_rate": fn / (tp + fn) if tp + fn else 0.0,
        "fp_rate": fp / (tn + fp) if tn + fp else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "stored_confusion_disagreement_n": disagreement,
    }


def update_lookup(
    lookup: MutableMapping[str, Tuple[str, str]],
    name: object,
    icd: object,
    category: object,
    conflicts: List[str],
) -> None:
    display = str(name or "").strip()
    if not display or normalized(display) in {
        "abstain", "nan", "none", "unknown", "?"
    }:
        return
    value = (str(icd or "").strip(), str(category or "").strip())
    if not any(value):
        return
    key = normalized(display)
    if key in lookup and lookup[key] != value:
        conflicts.append(
            f"{display}: {lookup[key]!r} versus {value!r}"
        )
    else:
        lookup[key] = value


def reconstruct_lookup(
    diagnostic_files: List[Path],
    output: Path,
) -> List[str]:
    lookup: Dict[str, Tuple[str, str]] = {}
    display_names: Dict[str, str] = {}
    conflicts: List[str] = []
    for path in diagnostic_files:
        for row in read_rows(path):
            pairs = [
                (
                    row.get("ground_truth"),
                    row.get("gt_icd10"),
                    row.get("gt_category"),
                ),
                (
                    row.get("prediction_top1"),
                    row.get("prediction_top1_icd10"),
                    row.get("prediction_top1_category"),
                ),
            ]
            pairs.extend(
                (
                    row.get(f"prediction_top5_{index}"),
                    row.get(f"prediction_top5_{index}_icd10"),
                    row.get(f"prediction_top5_{index}_category"),
                )
                for index in range(1, 6)
            )
            for name, icd, category in pairs:
                key = normalized(name)
                if key and key not in display_names:
                    display_names[key] = str(name).strip()
                update_lookup(lookup, name, icd, category, conflicts)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "diagnosis_name", "icd10", "category", "provenance",
            "independently_verified",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(lookup):
            icd, category = lookup[key]
            writer.writerow({
                "diagnosis_name": display_names[key],
                "icd10": icd,
                "category": category,
                "provenance": "reconstructed_from_release_v1",
                "independently_verified": "false",
            })
    return conflicts


def write_metrics(rows: List[Mapping[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(DIAG_COLUMNS + FOOD_COLUMNS))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    this = Path(__file__).resolve()
    repo_root = this.parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=repo_root / "results" / "release_v1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "results" / "release_v1"
        / "metrics_recomputed.csv",
    )
    parser.add_argument(
        "--lookup-output",
        type=Path,
        default=repo_root / "src" / "openCHA" / "data"
        / "symptom_diagnosis" / "diagnosis_lookup_release_v1.csv",
    )
    args = parser.parse_args()

    diagnostic_files = sorted(
        path for path in
        (args.release_dir / "diagnostic_ambiguity_task").glob("*__*.csv")
        if path.name != "combined_all.csv"
    )
    food_files = sorted(
        path for path in
        (args.release_dir / "food_safety_task").glob("*__*.csv")
        if path.name != "combined_all.csv"
    )
    if not diagnostic_files or not food_files:
        raise FileNotFoundError(
            f"Expected release CSVs under {args.release_dir}"
        )

    metrics = [diagnosis_metrics(path) for path in diagnostic_files]
    metrics.extend(food_metrics(path) for path in food_files)
    write_metrics(metrics, args.output)
    conflicts = reconstruct_lookup(diagnostic_files, args.lookup_output)
    if conflicts:
        raise ValueError(
            "Conflicting diagnosis lookup values found:\n"
            + "\n".join(conflicts[:20])
        )

    print(f"Wrote {len(metrics)} metric rows to {args.output}")
    print(f"Wrote release reference lookup to {args.lookup_output}")


if __name__ == "__main__":
    main()
