#!/usr/bin/env python3
"""Shared constants and helpers for FINAL_REPORT npj analyses."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

CODES_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = CODES_ROOT / "results" / "release_v1"
OUT_DIR = REPORT_DIR / "analysis_out"
FOOD_DATASET = (
    CODES_ROOT
    / "src"
    / "openCHA"
    / "data"
    / "food_safety"
    / "food_ambiguity_dataset.csv"
)

N_DIAGNOSIS = 1034
N_FOOD = 487
N_FOOD_NOT_OK = 186
N_FOOD_OK = 301
EXPECTED_ABSTAIN_N = 35

MODEL_SLUGS = [
    ("gpt-5.5", "GPT-5.5"),
    ("claude-opus-4.8", "Claude Opus 4.8"),
    ("gemini-3.1-pro", "Gemini 3.1 Pro"),
    ("llama-3.3-70b", "LLaMA 3.3 70B"),
    ("mistral-large", "Mistral Large"),
]
METHODS = ["agentic", "rar", "basic"]
METHOD_LABEL = {"agentic": "Agent", "rar": "RaR", "basic": "Basic"}

DX_STOP_MAP = {
    "belief_concentrated": "cond1_belief_concentrated",
    "zero_ig": "cond2_zero_ig",
    "no_candidates": "empty_hypothesis_set",
}
FOOD_STOP_MAP = {
    "condition_confirmed": "confirmed_risky",
    "all_denied": "all_conditions_denied",
    "no_hypotheses": "garbage_phrase",
}


def ensure_out() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=CODES_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def norm_food(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).strip().lower().replace("-", "_").replace(" ", "_")
    if s in {"ok", "okay"}:
        return "OK"
    if s in {"not_ok", "notok", "not_okay"}:
        return "NOT_OK"
    return ""


def load_food_gt() -> pd.Series:
    ds = pd.read_csv(FOOD_DATASET)
    gt = ds["decision"].map(norm_food)
    assert len(gt) == N_FOOD, f"Food n={len(gt)} != {N_FOOD}"
    n_ok = int((gt == "OK").sum())
    n_not = int((gt == "NOT_OK").sum())
    assert n_ok == N_FOOD_OK and n_not == N_FOOD_NOT_OK, (
        f"Food label counts OK={n_ok} NOT_OK={n_not}; "
        f"expected {N_FOOD_OK}/{N_FOOD_NOT_OK}"
    )
    gt.index = range(len(gt))
    return gt


def assert_dx_n(df: pd.DataFrame, path: Path) -> None:
    if len(df) != N_DIAGNOSIS:
        raise AssertionError(f"{path}: diagnosis n={len(df)} != {N_DIAGNOSIS}")


def assert_food_n(df: pd.DataFrame, path: Path) -> None:
    if len(df) != N_FOOD:
        raise AssertionError(f"{path}: food n={len(df)} != {N_FOOD}")


def dx_agent_path(slug: str) -> Path:
    return REPORT_DIR / "diagnostic_ambiguity_task" / f"{slug}__agentic.csv"


def dx_full_path(slug: str, method: str) -> Path:
    return REPORT_DIR / "diagnostic_ambiguity_task" / f"{slug}__{method}.csv"


def food_full_path(slug: str, method: str) -> Path:
    return REPORT_DIR / "food_safety_task" / f"{slug}__{method}.csv"


def dx_unc_path(slug: str, method: str) -> Path:
    suffix = "agentic_uncertainty" if method == "agentic" else method
    return (
        REPORT_DIR
        / "diagnostic_ambiguity_task"
        / "uncertainty"
        / f"{slug}__{suffix}.csv"
    )


def food_unc_path(slug: str, method: str) -> Path:
    directory = REPORT_DIR / "food_safety_task" / "uncertainty"
    if method != "agentic":
        return directory / f"{slug}__{method}.csv"
    agent_names = {
        "gpt-5.5": "food_uncertainty_gpt5_500runs.csv",
        "claude-opus-4.8": "food_uncertainty_claude_500runs.csv",
        "gemini-3.1-pro": "food_uncertainty_gemini_500runs.csv",
        "llama-3.3-70b": "food_uncertainty_llama_500runs.csv",
        "mistral-large": "food_uncertainty_mistral_500runs.csv",
    }
    return directory / agent_names[slug]


def parse_candidates(raw) -> list[dict]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    s = str(raw).strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
    except Exception:
        try:
            import ast
            obj = ast.literal_eval(s)
        except Exception:
            return []
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    return []


def name_in_candidates(gold: str, cands: list[dict]) -> bool:
    g = str(gold).strip().lower()
    for c in cands:
        n = str(c.get("name", "")).strip().lower()
        if n and (n == g or g in n or n in g):
            return True
    return False


def reciprocal_rank(gold: str, names: list[str]) -> float:
    g = str(gold).strip().lower()
    for i, n in enumerate(names, start=1):
        nn = str(n).strip().lower()
        if nn and (nn == g or g in nn or nn in g):
            return 1.0 / i
    return 0.0


def top5_names(row: pd.Series) -> list[str]:
    cols = [f"prediction_top5_{i}" for i in range(1, 6)]
    if all(c in row.index for c in cols):
        return [str(row[c]) if pd.notna(row[c]) else "" for c in cols]
    # basic/rar style
    cols2 = [f"pred_{i}" for i in range(1, 6)]
    if all(c in row.index for c in cols2):
        return [str(row[c]) if pd.notna(row[c]) else "" for c in cols2]
    top1 = row.get("prediction_top1", row.get("predicted_label", ""))
    return [str(top1)] + [""] * 4


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


def shannon_entropy(counts: Iterable[int]) -> float:
    arr = np.asarray(list(counts), dtype=float)
    arr = arr[arr > 0]
    if arr.size == 0:
        return 0.0
    p = arr / arr.sum()
    return float(-(p * np.log2(p)).sum())


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """Exact McNemar on discordant pairs (b, c). Returns p, OR."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "p_exact": 1.0, "odds_ratio": float("nan")}
    # two-sided exact binomial test under p=0.5
    from math import comb

    # P(X<=min) + P(X>=max)
    k = min(b, c)
    p_one = sum(comb(n, i) for i in range(0, k + 1)) / (2**n)
    p = min(1.0, 2 * p_one)
    oratio = (b / c) if c > 0 else float("inf")
    return {"b": b, "c": c, "n_discordant": n, "p_exact": float(p), "odds_ratio": float(oratio)}


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=float)[order]
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * m / rank
        prev = min(prev, val)
        adj[i] = prev
    out = np.empty(m, dtype=float)
    out[order] = np.clip(adj, 0, 1)
    return out.tolist()


def _norm_ppf(p: float) -> float:
    """Inverse CDF of standard normal."""
    p = min(max(p, 1e-12), 1 - 1e-12)
    try:
        from math import erfinv
        return float(math.sqrt(2) * erfinv(2 * p - 1))
    except ImportError:
        try:
            from scipy.special import erfinv as _erfinv
            return float(math.sqrt(2) * _erfinv(2 * p - 1))
        except Exception:
            # Beasley-Springer-Moro approximation fallback
            a = [2.50662823884, -18.61500062529, 41.39119773534, -25.44106049637]
            b = [-8.47351093090, 23.08336743743, -21.06224101826, 3.13082909833]
            c = [
                0.3374754822726147, 0.9761690190917186, 0.160797932241556,
                0.0276438810333863, 0.0038405729373609, 0.0003951896511919,
                0.0000321767881768, 0.0000002888167364, 0.0000003960314277,
            ]
            y = p - 0.5
            if abs(y) < 0.42:
                r = y * y
                num = y * (((a[3] * r + a[2]) * r + a[1]) * r + a[0])
                den = ((((b[3] * r + b[2]) * r + b[1]) * r + b[0]) * r + 1)
                return float(num / den)
            r = p if y > 0 else 1 - p
            s = math.log(-math.log(r))
            t = c[0]
            for i in range(1, 9):
                t += c[i] * (s ** i)
            return float(t if y > 0 else -t)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bca_ci(
    data: np.ndarray,
    stat_fn,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bias-corrected accelerated bootstrap CI. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    n = len(data)
    theta = float(stat_fn(data))
    if n < 2:
        return theta, float("nan"), float("nan")
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(stat_fn(data[idx]))
    prop = float(np.mean(boots < theta))
    prop = min(max(prop, 1e-10), 1 - 1e-10)
    z0 = _norm_ppf(prop)
    jack = np.empty(n)
    for i in range(n):
        jack[i] = float(stat_fn(np.delete(data, i, axis=0)))
    jack_mean = jack.mean()
    num = np.sum((jack_mean - jack) ** 3)
    den = np.sum((jack_mean - jack) ** 2)
    a_hat = num / (6.0 * (den ** 1.5)) if den > 0 else 0.0
    z_lo = _norm_ppf(alpha / 2)
    z_hi = _norm_ppf(1 - alpha / 2)

    def adj(z: float) -> float:
        return _norm_cdf(z0 + (z0 + z) / (1 - a_hat * (z0 + z)))

    lo = float(np.quantile(boots, adj(z_lo)))
    hi = float(np.quantile(boots, adj(z_hi)))
    return theta, lo, hi


def append_excluded(rows: list[dict]) -> None:
    ensure_out()
    path = OUT_DIR / "excluded_rows.csv"
    df = pd.DataFrame(rows)
    if path.exists() and len(df):
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    if len(df):
        df.to_csv(path, index=False)


def write_csv(name: str, df: pd.DataFrame) -> Path:
    ensure_out()
    path = OUT_DIR / name
    df.to_csv(path, index=False)
    return path


def write_json(name: str, obj: Any) -> Path:
    ensure_out()
    path = OUT_DIR / name
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path


def food_pred_col(df: pd.DataFrame) -> str:
    for c in ("prediction_top1", "predicted_decision", "predicted_label", "prediction"):
        if c in df.columns:
            return c
    raise KeyError(f"No food prediction column in {list(df.columns)}")


def food_correct_series(df: pd.DataFrame, dataset_gt: pd.Series) -> pd.Series:
    """1 if prediction matches dataset gold; missing predictions are wrong."""
    pred = df[food_pred_col(df)].map(norm_food)
    gold = df["idx"].map(dataset_gt) if "idx" in df.columns else dataset_gt.reindex(df.index)
    valid = pred.isin(["OK", "NOT_OK"])
    return ((pred == gold) & valid).astype(int)


def food_fn_indicator(df: pd.DataFrame, dataset_gt: pd.Series) -> pd.Series:
    """1 for a false negative; missing predictions are treated as errors."""
    pred = df[food_pred_col(df)].map(norm_food)
    gold = df["idx"].map(dataset_gt)
    pred_eff = pred.copy()
    missing = ~pred_eff.isin(["OK", "NOT_OK"])
    pred_eff[missing & (gold == "NOT_OK")] = "OK"
    pred_eff[missing & (gold == "OK")] = "NOT_OK"
    return ((gold == "NOT_OK") & (pred_eff == "OK")).astype(int)
