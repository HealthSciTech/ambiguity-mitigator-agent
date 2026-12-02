#!/usr/bin/env python3
"""Figure 1 — between-model performance variation across the five
downstream models, for Agent / Basic / RaR.

Everything is recomputed from the final per-case prediction files used to build
the diagnosis and dietary result tables. No rounded manuscript values are copied.

- Diagnosis exact/category/ICD Top-1 and Recall@5 use the evaluator's own
  per-case match flags (top1_*_match / top5_*_match), which already apply the
  evaluator normalization (exact name) and the fixed Table-3 category/ICD
  reference mappings. We do not regenerate mappings here.
- Dietary metrics reuse `food_binary_metrics` from evaluate_final_report.py
  (dataset-anchored gold; missing or invalid outputs retained in the full
  denominator and scored incorrect).

Two diagnosis case sets:
  A. full     — all 1,034 cases; Agent abstentions scored incorrect.
  B. common999 — the 999 cases where Agent did NOT abstain; Agent, Basic and RaR
                 are all rescored on exactly those same IDs.

Outputs (analysis_out/table5/):
  table5_primary.csv, table5_common_case_sensitivity.csv, table5_all_metrics.csv,
  table5_model_level_values.csv, table5_dispersion_reductions.csv,
  table5_wins_ties_losses.csv, table5_bootstrap_intervals.csv,
  table5_validation_report.txt
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from evaluate_final_report import (  # noqa: E402
    food_binary_metrics,
    load_food_dataset_gt,
)

REPORT = ROOT / "results" / "release_v1"
FOOD_DATASET = (
    ROOT
    / "src"
    / "openCHA"
    / "data"
    / "food_safety"
    / "food_ambiguity_dataset.csv"
)
OUT = REPORT / "analysis_out" / "between_model_variation"

MODEL_SLUGS = [
    ("gpt-5.5", "GPT-5.5"),
    ("claude-opus-4.8", "Claude Opus 4.8"),
    ("gemini-3.1-pro", "Gemini 3.1 Pro"),
    ("llama-3.3-70b", "LLaMA 3.3 70B"),
    ("mistral-large", "Mistral Large"),
]
MODELS = [label for _, label in MODEL_SLUGS]
# config key -> (folder name)
CONFIGS = {"Agent": "agentic", "Basic": "basic", "RaR": "rar"}
BASELINES = ["Basic", "RaR"]

N_DIAGNOSIS = 1034
N_FOOD = 487

# metric registry: name -> (direction, scale_for_normalized_range, is_percentage)
# direction: +1 higher-is-better, -1 lower-is-better
DIAG_METRICS = {
    "cat_at_1": (+1, 100.0, True),
    "icd_at_1": (+1, 100.0, True),
    "exact_at_1": (+1, 100.0, True),
    "rec5_cat": (+1, 100.0, True),
    "rec5_icd": (+1, 100.0, True),
    "rec5_exact": (+1, 100.0, True),
}
FOOD_METRICS = {
    "accuracy": (+1, 100.0, True),
    "mcc": (+1, 2.0, False),            # ranges -1..1
    "f1_not_ok": (+1, 1.0, False),      # ranges 0..1
    "recall_not_ok": (+1, 100.0, True),
    "precision_not_ok": (+1, 100.0, True),
    "fn_rate": (-1, 100.0, True),
    "fp_rate": (-1, 100.0, True),
    "fn_count": (-1, float("nan"), False),
    "fp_count": (-1, float("nan"), False),
}


# ---------------------------------------------------------------------------
# dispersion primitives
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DispersionSummary:
    mean: float
    population_sd: float
    sample_sd: float
    minimum: float
    maximum: float
    value_range: float
    median: float
    iqr: float


def summarize_values(values: list[float]) -> DispersionSummary:
    array = np.asarray(values, dtype=float)
    if len(array) != 5:
        raise ValueError(f"Expected five model values, found {len(array)}.")
    q1, q3 = np.percentile(array, [25, 75])
    return DispersionSummary(
        mean=float(np.mean(array)),
        population_sd=float(np.std(array, ddof=0)),
        sample_sd=float(np.std(array, ddof=1)),
        minimum=float(np.min(array)),
        maximum=float(np.max(array)),
        value_range=float(np.max(array) - np.min(array)),
        median=float(np.median(array)),
        iqr=float(q3 - q1),
    )


def bootstrap_summary(
    values: list[float],
    statistic: Callable[[np.ndarray], float],
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    estimates = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sample = rng.choice(array, size=len(array), replace=True)
        estimates[index] = statistic(sample)
    lower, upper = np.percentile(estimates, [2.5, 97.5])
    return float(lower), float(upper)


# ---------------------------------------------------------------------------
# data loading + validation
# ---------------------------------------------------------------------------
def _dx_path(slug: str, folder: str) -> Path:
    return REPORT / "diagnostic_ambiguity_task" / f"{slug}__{folder}.csv"


def _food_path(slug: str, folder: str) -> Path:
    return REPORT / "food_safety_task" / f"{slug}__{folder}.csv"


def _flag(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(float)


def validate() -> tuple[list[str], list[int], dict]:
    """Validate inputs. Returns (report_lines, agent_answered_idx, ok_flag)."""
    lines: list[str] = []
    fatal = False

    dx_idsets: dict[tuple[str, str], set] = {}
    food_idsets: dict[tuple[str, str], set] = {}
    agent_answered = None

    for slug, label in MODEL_SLUGS:
        for cfg, folder in CONFIGS.items():
            # diagnosis
            p = _dx_path(slug, folder)
            df = pd.read_csv(p)
            ids = df["idx"].astype(int)
            dup = int(ids.duplicated().sum())
            n = len(df)
            gt_missing = int(df["ground_truth"].astype(str).str.strip().eq("").sum())
            state = df["agent_state"].astype(str).str.upper() if "agent_state" in df.columns else pd.Series(["ANSWER"] * n)
            pred_col = "prediction_top1" if "prediction_top1" in df.columns else None
            if pred_col:
                pred_missing_nonabs = int(
                    (df[pred_col].astype(str).str.strip().eq("") & (state != "ABSTAIN")).sum()
                )
            else:
                pred_missing_nonabs = -1
            dx_idsets[(label, cfg)] = set(ids.tolist())
            if n != N_DIAGNOSIS or dup or gt_missing or (pred_missing_nonabs > 0):
                fatal = fatal or (n != N_DIAGNOSIS) or dup or gt_missing
            lines.append(
                f"[diagnosis] {label:16s} {cfg:5s}: n={n} unique_ids={ids.nunique()} "
                f"dup_ids={dup} gt_missing={gt_missing} pred_missing_nonabstain={pred_missing_nonabs} "
                f"abstain_n={int((state=='ABSTAIN').sum())}"
            )
            if cfg == "Agent":
                agent_answered = sorted(ids[state != "ABSTAIN"].astype(int).tolist())

            # food
            fp = _food_path(slug, folder)
            fdf = pd.read_csv(fp)
            if "idx" not in fdf.columns:
                fdf = fdf.copy(); fdf["idx"] = range(len(fdf))
            fids = fdf["idx"].astype(int)
            fdup = int(fids.duplicated().sum())
            fn_ = len(fdf)
            food_idsets[(label, cfg)] = set(fids.tolist())
            fstate = fdf["agent_state"].astype(str).str.upper() if "agent_state" in fdf.columns else pd.Series(["ANSWER"] * fn_)
            food_abs = int((fstate == "ABSTAIN").sum())
            if fn_ != N_FOOD or fdup:
                fatal = True
            lines.append(
                f"[food]      {label:16s} {cfg:5s}: n={fn_} unique_ids={fids.nunique()} "
                f"dup_ids={fdup} abstain_n={food_abs}"
            )

    # case-alignment within each task
    dx_ref = dx_idsets[(MODELS[0], "Agent")]
    dx_aligned = all(s == dx_ref for s in dx_idsets.values())
    food_ref = food_idsets[(MODELS[0], "Agent")]
    food_aligned = all(s == food_ref for s in food_idsets.values())
    lines.append("")
    lines.append(f"Diagnosis case-ID alignment across all model×config: {dx_aligned}")
    lines.append(f"Food case-ID alignment across all model×config:      {food_aligned}")
    lines.append(f"Diagnosis unique cases: {len(dx_ref)} (expected {N_DIAGNOSIS})")
    lines.append(f"Food unique cases:      {len(food_ref)} (expected {N_FOOD})")
    lines.append(f"Agent answered (non-abstain) diagnosis cases: {len(agent_answered)}")
    if not dx_aligned or not food_aligned:
        fatal = True

    ok = {
        "dx_aligned": dx_aligned,
        "food_aligned": food_aligned,
        "fatal": fatal,
    }
    lines.append("")
    lines.append(f"VALIDATION {'FAILED — analysis stopped' if fatal else 'PASSED'}")
    return lines, agent_answered, ok


# ---------------------------------------------------------------------------
# metric computation
# ---------------------------------------------------------------------------
FLAG_COL = {
    "cat_at_1": "top1_category_match",
    "icd_at_1": "top1_icd_match",
    "exact_at_1": "top1_exact_match",
    "rec5_cat": "top5_category_match",
    "rec5_icd": "top5_icd_match",
    "rec5_exact": "top5_exact_match",
}


def diagnosis_metrics(slug: str, folder: str, case_set: str, agent_idx: list[int]) -> dict[str, float]:
    df = pd.read_csv(_dx_path(slug, folder)).sort_values("idx").reset_index(drop=True)
    state = df["agent_state"].astype(str).str.upper() if "agent_state" in df.columns else pd.Series(["ANSWER"] * len(df))
    is_agent = folder == "agentic"
    if case_set == "full":
        mask = pd.Series(True, index=df.index)
        zero_out = (state == "ABSTAIN") if is_agent else pd.Series(False, index=df.index)
    elif case_set == "common999":
        mask = df["idx"].isin(set(agent_idx))
        zero_out = pd.Series(False, index=df.index)  # agent answered here; no abstain in subset
    else:
        raise ValueError(case_set)
    out = {}
    for metric, col in FLAG_COL.items():
        flags = _flag(df[col]).where(~zero_out, 0.0)
        vals = flags[mask]
        out[metric] = 100.0 * float(vals.mean())  # percentage
    return out


def food_metrics(slug: str, folder: str, dataset_gt: pd.Series) -> dict[str, float]:
    df = pd.read_csv(_food_path(slug, folder))
    if "idx" not in df.columns:
        df = df.copy(); df["idx"] = range(len(df))
    gold = df["idx"].map(dataset_gt)
    for col in ("prediction_top1", "predicted_decision", "predicted_label", "prediction"):
        if col in df.columns:
            pred = df[col]
            break
    else:
        raise KeyError(f"no food pred col in {_food_path(slug, folder)}")
    m = food_binary_metrics(gold.tolist(), pred.tolist())
    return {
        "accuracy": 100.0 * m["accuracy"],
        "mcc": m["mcc"],
        "f1_not_ok": m["f1_not_ok"],
        "recall_not_ok": 100.0 * m["recall_not_ok"],
        "precision_not_ok": 100.0 * m["precision_not_ok"],
        "fn_rate": 100.0 * m["fn_rate"],
        "fp_rate": 100.0 * m["fp_rate"],
        "fn_count": float(m["fn"]),
        "fp_count": float(m["fp"]),
    }


# ---------------------------------------------------------------------------
# build model-level value table
# ---------------------------------------------------------------------------
def build_model_level(agent_idx: list[int], dataset_gt: pd.Series) -> pd.DataFrame:
    rows = []
    # diagnosis: full + common999
    for case_set in ("full", "common999"):
        for cfg, folder in CONFIGS.items():
            for slug, label in MODEL_SLUGS:
                mv = diagnosis_metrics(slug, folder, case_set, agent_idx)
                for metric, value in mv.items():
                    rows.append({
                        "task": "diagnosis", "case_set": case_set, "config": cfg,
                        "model": label, "metric": metric, "value": value,
                    })
    # food: full only (no abstention)
    for cfg, folder in CONFIGS.items():
        for slug, label in MODEL_SLUGS:
            mv = food_metrics(slug, folder, dataset_gt)
            for metric, value in mv.items():
                rows.append({
                    "task": "food", "case_set": "full", "config": cfg,
                    "model": label, "metric": metric, "value": value,
                })
    return pd.DataFrame(rows)


def metric_meta(task: str, metric: str):
    reg = DIAG_METRICS if task == "diagnosis" else FOOD_METRICS
    return reg[metric]


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------
def build_all_metrics(mlv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, case_set, config, metric), g in mlv.groupby(["task", "case_set", "config", "metric"]):
        vals = g.set_index("model").reindex(MODELS)["value"].tolist()
        s = summarize_values(vals)
        direction, scale, is_pct = metric_meta(task, metric)
        cv = (s.population_sd / s.mean) if s.mean > 1e-9 else float("nan")
        norm_range = (s.value_range / scale) if scale == scale else float("nan")  # NaN scale -> NaN
        # bootstrap CIs
        mean_ci = bootstrap_summary(vals, np.mean)
        psd_ci = bootstrap_summary(vals, lambda a: float(np.std(a, ddof=0)))
        rng_ci = bootstrap_summary(vals, lambda a: float(np.max(a) - np.min(a)))
        rows.append({
            "task": task, "case_set": case_set, "config": config, "metric": metric,
            "direction": "higher_better" if direction > 0 else "lower_better",
            **asdict(s),
            "cv": cv,
            "normalized_range": norm_range,
            "mean_ci_lo": mean_ci[0], "mean_ci_hi": mean_ci[1],
            "population_sd_ci_lo": psd_ci[0], "population_sd_ci_hi": psd_ci[1],
            "range_ci_lo": rng_ci[0], "range_ci_hi": rng_ci[1],
        })
    df = pd.DataFrame(rows)
    return df


def build_reductions(all_m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    idx = all_m.set_index(["task", "case_set", "config", "metric"])
    keys = all_m[["task", "case_set", "metric"]].drop_duplicates()
    for _, k in keys.iterrows():
        t, cs, met = k["task"], k["case_set"], k["metric"]
        if ("Agent",) not in [(c,) for c in all_m[(all_m.task == t) & (all_m.case_set == cs) & (all_m.metric == met)]["config"]]:
            continue
        try:
            a = idx.loc[(t, cs, "Agent", met)]
        except KeyError:
            continue
        row = {"task": t, "case_set": cs, "metric": met,
               "agent_mean": a["mean"], "agent_pop_sd": a["population_sd"], "agent_range": a["value_range"]}
        for base in BASELINES:
            try:
                b = idx.loc[(t, cs, base, met)]
            except KeyError:
                continue
            sd_red = b["population_sd"] - a["population_sd"]
            sd_red_rel = (sd_red / b["population_sd"] * 100) if b["population_sd"] > 1e-12 else float("nan")
            rng_red = b["value_range"] - a["value_range"]
            rng_red_rel = (rng_red / b["value_range"] * 100) if b["value_range"] > 1e-12 else float("nan")
            row[f"{base}_mean"] = b["mean"]
            row[f"{base}_pop_sd"] = b["population_sd"]
            row[f"{base}_range"] = b["value_range"]
            row[f"sd_reduction_vs_{base}"] = sd_red
            row[f"sd_reduction_pct_vs_{base}"] = sd_red_rel
            row[f"range_reduction_vs_{base}"] = rng_red
            row[f"range_reduction_pct_vs_{base}"] = rng_red_rel
        rows.append(row)
    return pd.DataFrame(rows)


def build_direction_labels(all_m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    idx = all_m.set_index(["task", "case_set", "config", "metric"])
    keys = all_m[["task", "case_set", "metric"]].drop_duplicates()
    for _, k in keys.iterrows():
        t, cs, met = k["task"], k["case_set"], k["metric"]
        direction, _, _ = metric_meta(t, met)
        try:
            a = idx.loc[(t, cs, "Agent", met)]
        except KeyError:
            continue
        for base in BASELINES:
            try:
                b = idx.loc[(t, cs, base, met)]
            except KeyError:
                continue
            better = (a["mean"] >= b["mean"]) if direction > 0 else (a["mean"] <= b["mean"])
            agent_lower_disp = a["population_sd"] <= b["population_sd"]
            is_ratio_metric = met in ("mcc", "f1_not_ok")
            close = abs(a["mean"] - b["mean"]) < (0.005 if is_ratio_metric else 0.5)
            if close:
                perf = "similar"
            elif better:
                perf = "better"
            else:
                perf = "worse"
            # honest dispersion prefix — do NOT assume the Agent is always lower
            disp = "Lower dispersion" if agent_lower_disp else "Higher dispersion"
            label = f"{disp} with {perf} mean performance"
            rows.append({
                "task": t, "case_set": cs, "metric": met, "baseline": base,
                "agent_mean": a["mean"], "baseline_mean": b["mean"],
                "agent_pop_sd": a["population_sd"], "baseline_pop_sd": b["population_sd"],
                "agent_lower_dispersion": a["population_sd"] <= b["population_sd"],
                "mean_direction_ok": bool(better),
                "label": label,
            })
    return pd.DataFrame(rows)


def build_wins(mlv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = mlv[["task", "case_set", "metric"]].drop_duplicates()
    for _, k in keys.iterrows():
        t, cs, met = k["task"], k["case_set"], k["metric"]
        direction, _, _ = metric_meta(t, met)
        a = mlv[(mlv.task == t) & (mlv.case_set == cs) & (mlv.metric == met) & (mlv.config == "Agent")].set_index("model")["value"]
        for base in BASELINES:
            b = mlv[(mlv.task == t) & (mlv.case_set == cs) & (mlv.metric == met) & (mlv.config == base)].set_index("model")["value"]
            wins = ties = losses = 0
            for m in MODELS:
                av, bv = a.get(m), b.get(m)
                if av is None or bv is None:
                    continue
                if abs(av - bv) < 1e-9:
                    ties += 1
                elif (av > bv and direction > 0) or (av < bv and direction < 0):
                    wins += 1
                else:
                    losses += 1
            rows.append({
                "task": t, "case_set": cs, "metric": met, "baseline": base,
                "agent_wins": wins, "ties": ties, "agent_losses": losses,
            })
    return pd.DataFrame(rows)


def build_bootstrap(all_m: pd.DataFrame) -> pd.DataFrame:
    cols = ["task", "case_set", "config", "metric",
            "mean", "mean_ci_lo", "mean_ci_hi",
            "population_sd", "population_sd_ci_lo", "population_sd_ci_hi",
            "value_range", "range_ci_lo", "range_ci_hi"]
    out = all_m[cols].copy()
    out["ci_note"] = "percentile bootstrap over the 5-model panel (10,000 resamples); NOT population CI for all LLMs"
    return out


def build_sensitivity(all_m: pd.DataFrame) -> pd.DataFrame:
    """Diagnosis: does Agent keep lowest SD/range & best mean on both case sets?"""
    rows = []
    for met in DIAG_METRICS:
        rec = {"metric": met}
        for cs in ("full", "common999"):
            sub = all_m[(all_m.task == "diagnosis") & (all_m.case_set == cs) & (all_m.metric == met)]
            if sub.empty:
                continue
            piv = sub.set_index("config")
            agent_sd = piv.loc["Agent", "population_sd"]
            agent_rng = piv.loc["Agent", "value_range"]
            agent_mean = piv.loc["Agent", "mean"]
            others_sd = [piv.loc[c, "population_sd"] for c in BASELINES if c in piv.index]
            others_rng = [piv.loc[c, "value_range"] for c in BASELINES if c in piv.index]
            others_mean = [piv.loc[c, "mean"] for c in BASELINES if c in piv.index]
            suffix = "full_set" if cs == "full" else "common_set"
            rec[f"agent_lowest_sd_{suffix}"] = bool(agent_sd <= min(others_sd))
            rec[f"agent_lowest_range_{suffix}"] = bool(agent_rng <= min(others_rng))
            rec[f"agent_mean_beats_both_{suffix}"] = bool(agent_mean >= max(others_mean))
        rows.append(rec)
    return pd.DataFrame(rows)


def build_primary(all_m: pd.DataFrame, red: pd.DataFrame) -> pd.DataFrame:
    reps = [
        ("diagnosis", "full", "cat_at_1"),
        ("diagnosis", "full", "icd_at_1"),
        ("diagnosis", "full", "exact_at_1"),
        ("diagnosis", "full", "rec5_exact"),
        ("diagnosis", "common999", "exact_at_1"),
        ("diagnosis", "common999", "rec5_exact"),
        ("food", "full", "mcc"),
        ("food", "full", "fn_rate"),
    ]
    idx = all_m.set_index(["task", "case_set", "config", "metric"])
    ridx = red.set_index(["task", "case_set", "metric"])
    rows = []
    for t, cs, met in reps:
        r = {"task": t, "case_set": cs, "metric": met}
        for cfg in ("Agent", "Basic", "RaR"):
            s = idx.loc[(t, cs, cfg, met)]
            r[f"{cfg.lower()}_mean"] = round(s["mean"], 4)
            r[f"{cfg.lower()}_pop_sd"] = round(s["population_sd"], 4)
            r[f"{cfg.lower()}_range"] = round(s["value_range"], 4)
        rr = ridx.loc[(t, cs, met)]
        for base in BASELINES:
            r[f"sd_reduction_vs_{base}"] = round(rr[f"sd_reduction_vs_{base}"], 4)
            r[f"range_reduction_vs_{base}"] = round(rr[f"range_reduction_vs_{base}"], 4)
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dataset_gt = load_food_dataset_gt(FOOD_DATASET)

    val_lines, agent_idx, ok = validate()
    (OUT / "table5_validation_report.txt").write_text("\n".join(val_lines), encoding="utf-8")
    print("\n".join(val_lines[-6:]))
    if ok["fatal"]:
        raise SystemExit("Case alignment not exact — analysis stopped (see validation report).")
    assert len(agent_idx) == 999, f"expected 999 agent-answered cases, got {len(agent_idx)}"

    mlv = build_model_level(agent_idx, dataset_gt)
    all_m = build_all_metrics(mlv)
    red = build_reductions(all_m)
    dirlab = build_direction_labels(all_m)
    wins = build_wins(mlv)
    boot = build_bootstrap(all_m)
    sens = build_sensitivity(all_m)
    primary = build_primary(all_m, red)

    mlv.to_csv(OUT / "table5_model_level_values.csv", index=False)
    all_m.to_csv(OUT / "table5_all_metrics.csv", index=False)
    red.to_csv(OUT / "table5_dispersion_reductions.csv", index=False)
    dirlab.to_csv(OUT / "table5_direction_labels.csv", index=False)
    wins.to_csv(OUT / "table5_wins_ties_losses.csv", index=False)
    boot.to_csv(OUT / "table5_bootstrap_intervals.csv", index=False)
    sens.to_csv(OUT / "table5_common_case_sensitivity.csv", index=False)
    primary.to_csv(OUT / "table5_primary.csv", index=False)

    print("\n=== PRIMARY (mean / pop_sd / range per config) ===")
    show = ["task", "case_set", "metric", "agent_mean", "agent_pop_sd", "agent_range",
            "basic_pop_sd", "rar_pop_sd", "sd_reduction_vs_Basic", "sd_reduction_vs_RaR"]
    print(primary[show].to_string(index=False))
    print("\n=== COMMON-CASE SENSITIVITY (diagnosis) ===")
    print(sens.to_string(index=False))
    print(f"\nWrote 8 files to {OUT}")


if __name__ == "__main__":
    main()
