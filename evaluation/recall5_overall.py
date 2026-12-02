#!/usr/bin/env python3
"""Overall Recall@5 for diagnosis (denominator = all 1034; abstentions = miss).

Selective recall@5 divides only by answered cases; overall divides by every case,
so an ABSTAIN (no prediction) counts as a miss. For Basic/RaR (no abstentions)
overall == selective.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPORT = Path(__file__).resolve().parents[1] / "results" / "release_v1"
N = 1034
MODELS = ["gpt-5.5", "claude-opus-4.8", "gemini-3.1-pro", "llama-3.3-70b", "mistral-large"]
METHODS = ["agentic", "rar", "basic"]
COLS = {
    "rec5_exact": "top5_exact_match",
    "rec5_cat": "top5_category_match",
    "rec5_icd": "top5_icd_match",
}


def hits(series: pd.Series) -> int:
    # robust to bool / "True" / 1 / NaN (abstain rows are NaN/False -> miss)
    return int(
        series.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
        .astype(int)
        .sum()
    )


def main() -> None:
    rows = []
    for model in MODELS:
        for method in METHODS:
            p = REPORT / "diagnostic_ambiguity_task" / f"{model}__{method}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            assert len(df) == N, f"{p}: n={len(df)} != {N}"
            n_answered = int((df["agent_state"].astype(str).str.upper() != "ABSTAIN").sum()) \
                if "agent_state" in df.columns else N
            answered = (
                df["agent_state"].astype(str).str.upper() != "ABSTAIN"
                if "agent_state" in df.columns
                else pd.Series(True, index=df.index)
            )
            row = {"model": model, "method": method, "n": N, "n_answered": n_answered}
            for name, col in COLS.items():
                # Abstentions are excluded from the selective numerator and
                # contribute zero hits to the overall result.
                h = hits(df.loc[answered, col])
                row[f"{name}_hits"] = h
                row[f"{name}_overall"] = round(100 * h / N, 2)
                row[f"{name}_sel"] = round(100 * h / n_answered, 2)
            rows.append(row)
    out = pd.DataFrame(rows)
    out_path = REPORT / "analysis_out" / "recall5_overall.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    show = ["model", "method", "n_answered",
            "rec5_exact_overall", "rec5_cat_overall", "rec5_icd_overall",
            "rec5_exact_sel", "rec5_cat_sel", "rec5_icd_sel"]
    print(out[show].to_string(index=False))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
