#!/usr/bin/env python3
# =============================================================================
# align_dataset_to_umls.py
# =============================================================================
#
# Step 2 of the DxSxKG build pipeline.
# Maps every benchmark diagnosis and symptom string to a UMLS CUI.
#
# Matching pipeline (in priority order)
# ─────────────────────────────────────────────────────────────────────────────
#  1. Exact normalised match           — highest confidence
#  2. Explicit CUI override            — configs/manual_cui_overrides.yaml
#  3. Manual alias lookup (forward)    — configs/manual_synonyms.yaml
#  4. Manual alias lookup (reverse)    — O(1) pre-built index
#  5. Qualifier stripping              — removes prefixes AND suffixes like
#                                        "chronic", "acute", "nos", etc.
#  6. Partial match (first 3 words)    — DISABLED by default because it is
#                                        lower confidence.
#
# Output files (written to --out_dir)
# ─────────────────────────────────────────────────────────────────────────────
#  dx_alignment.csv        PATHOLOGY term -> CUI
#  sx_alignment.csv        symptom string -> CUI
#  collision_review.csv    Multi-CUI terms (review before experiments)
#  unmatched_terms.csv     Terms with no CUI found
#  alignment_report.txt    Human-readable coverage summary
#
# Usage
# ─────────────────────────────────────────────────────────────────────────────
#  python scripts/align_dataset_to_umls.py \
#      --data_dir  ../../data/symptom_diagnosis \
#      --nodes_csv output/nodes_strict.csv \
#      --norm2cuis output/norm2cuis_strict.json \
#      --synonyms  configs/manual_synonyms.yaml \
#      --cui_overrides configs/manual_cui_overrides.yaml \
#      --out_dir   output
#
# =============================================================================

from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import os
import sys
from collections import defaultdict

import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Normalisation ──────────────────────────────────────────────────────────────
#
# MUST be kept byte-for-byte identical across:
#   umls_extractor.py          uses:  normalise()
#   align_dataset_to_umls.py   uses:  normalise()   <- here
#   check_coverage.py          uses:  normalise()

def normalise(s: str) -> str:
    """
    Lowercase + collapse whitespace + strip parenthetical qualifiers.
    'Dyspnea (finding)' -> 'dyspnea'
    """
    if not s:
        return ""
    s = s.strip()
    if s.endswith(")") and "(" in s:
        base = s[:s.rfind("(")].strip()
        if base:
            s = base
    return " ".join(s.lower().split())


# ── Source vocabulary priority ─────────────────────────────────────────────────

PREFERRED_SOURCES = [
    "SNOMEDCT_US", "ICD10CM", "ICD10", "MSH", "NCI",
    "HPO", "OMIM", "MEDCIN", "MTH",
]


def source_rank(src: str) -> int:
    try:
        return PREFERRED_SOURCES.index(src)
    except ValueError:
        return 99


# ── Qualifier stripping ────────────────────────────────────────────────────────
#
# Strips both PREFIX and SUFFIX qualifiers so that:
#   "Chronic obstructive bronchitis" -> tries "obstructive bronchitis" (prefix)
#   "Pharyngitis nos"               -> tries "pharyngitis"             (suffix)

STRIP_QUALIFIERS = [
    "chronic", "acute", "recurrent", "idiopathic",
    "primary", "secondary", "nos", "unspecified",
    "syndrome", "disease", "disorder",
]


def strip_qualifiers(key: str) -> list[str]:
    """Return candidate strings after removing one qualifier at a time."""
    candidates = []
    words = key.split()
    for q in STRIP_QUALIFIERS:
        if words and words[-1] == q:           # suffix
            stripped = " ".join(words[:-1]).strip()
            if stripped:
                candidates.append(stripped)
        if words and words[0] == q:            # prefix
            stripped = " ".join(words[1:]).strip()
            if stripped:
                candidates.append(stripped)
    return candidates


# ── Data loaders ───────────────────────────────────────────────────────────────

def load_dataset_terms(data_dir: str) -> tuple[list[str], list[str]]:
    """
    Load all unique diagnosis and symptom strings from every split CSV.
    data_dir can be a directory (train/val/test/check CSVs) or a single file.
    """
    split_files = [
        "train_patient_dx_symptoms.csv",
        "val_patient_dx_symptoms.csv",
        "test_patient_dx_symptoms.csv",
        "check_patient_dx_symptoms.csv",
    ]

    if os.path.isfile(data_dir):
        dfs = [pd.read_csv(data_dir)]
    else:
        dfs = [
            pd.read_csv(os.path.join(data_dir, f))
            for f in split_files
            if os.path.exists(os.path.join(data_dir, f))
        ]
        if not dfs:
            for fname in sorted(os.listdir(data_dir)):
                if fname.endswith(".csv") and "symptoms" in fname.lower():
                    dfs.append(pd.read_csv(os.path.join(data_dir, fname)))
        if not dfs:
            log.error("No symptom CSV files found in: %s", data_dir)
            sys.exit(1)

    df = pd.concat(dfs, ignore_index=True)
    log.info("  Dataset: %s rows from %d file(s)", f"{len(df):,}", len(dfs))

    diagnoses: set[str] = set()
    symptoms:  set[str] = set()

    for dx in df["PATHOLOGY"].dropna():
        diagnoses.add(dx.strip())

    for col in ["FULL_SYMPTOMS", "REMAINING_SYMPTOMS", "REMOVED_SYMPTOMS"]:
        if col not in df.columns:
            continue
        for raw in df[col].dropna():
            try:
                for item in ast.literal_eval(str(raw)):
                    symptoms.add(item.strip())
            except Exception:
                continue

    return sorted(diagnoses), sorted(symptoms)


def load_norm2cuis(path: str) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_node_index(nodes_csv: str) -> tuple[dict, dict, dict]:
    """Returns (cui->label, cui->pref_source, cui->name)."""
    cui2label:  dict[str, str] = {}
    cui2source: dict[str, str] = {}
    cui2name:   dict[str, str] = {}
    with open(nodes_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cui2label[row["cui"]]  = row["label"]
            cui2source[row["cui"]] = row.get("pref_source", "")
            cui2name[row["cui"]]   = row["name"]
    return cui2label, cui2source, cui2name


def load_manual_synonyms(yaml_path: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    """
    Load configs/manual_synonyms.yaml.

    YAML structure:  dataset_term -> [umls_alias_1, umls_alias_2, ...]

    Returns
    -------
    forward : normalised_dataset_term -> [normalised_umls_aliases]
    reverse : normalised_umls_alias   -> normalised_dataset_term
              Pre-built O(1) index — no O(n^2) scanning.
    """
    if not os.path.exists(yaml_path):
        log.warning("Manual synonyms file not found: %s", yaml_path)
        return {}, {}

    with open(yaml_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not raw:
        return {}, {}

    forward: dict[str, list[str]] = {}
    reverse: dict[str, str]       = {}
    seen_keys: set[str]            = set()

    for k, vals in raw.items():
        nk = normalise(k)
        if nk in seen_keys:
            log.warning(
                "Duplicate key in manual_synonyms.yaml (second overwrites first): '%s'", k
            )
        seen_keys.add(nk)
        norm_vals = [normalise(v) for v in (vals or []) if v]
        forward[nk] = norm_vals
        for nv in norm_vals:
            if nv:
                reverse[nv] = nk

    log.info("  Synonyms: %d groups, %d reverse entries", len(forward), len(reverse))
    return forward, reverse


def load_cui_overrides(yaml_path: str) -> dict[str, str]:
    """Load normalized dataset-term → explicit CUI mappings."""
    if not os.path.exists(yaml_path):
        log.warning("Manual CUI override file not found: %s", yaml_path)
        return {}

    with open(yaml_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("manual_cui_overrides.yaml must contain a YAML mapping")

    overrides = {
        normalise(str(term)): str(cui).strip()
        for term, cui in raw.items()
        if term and cui
    }
    log.info("  Explicit CUI overrides: %d", len(overrides))
    return overrides


# ── Collision resolution ───────────────────────────────────────────────────────

def resolve_collision(
    cuis: list[str],
    expected_label: str,
    cui2label: dict,
    cui2source: dict,
) -> tuple[str, str]:
    if len(cuis) == 1:
        return cuis[0], "single_cui"

    label_matches = [c for c in cuis if cui2label.get(c) == expected_label]
    candidates    = label_matches if label_matches else cuis
    candidates    = sorted(candidates, key=lambda c: (source_rank(cui2source.get(c, "")), c))
    chosen        = candidates[0]

    note = (
        f"label_match ({len(cuis)} candidates)"
        if label_matches else
        f"label_mismatch_fallback ({len(cuis)} candidates)"
    )
    return chosen, note


# ── Single-term matcher ────────────────────────────────────────────────────────

def match_term(
    term: str,
    expected_label: str,
    norm2cuis: dict,
    forward: dict,
    reverse: dict,
    overrides: dict[str, str],
    cui2label: dict,
    cui2source: dict,
    allow_partial: bool = False,
) -> dict:
    empty = {"matched": False, "cui": "", "method": "",
             "confidence": "", "note": "", "all_cuis": []}

    def hit(cuis, method, confidence):
        cui, note = resolve_collision(cuis, expected_label, cui2label, cui2source)
        return {"matched": True, "cui": cui, "method": method,
                "confidence": confidence, "note": note, "all_cuis": cuis}

    key = normalise(term)

    # 1. Explicit CUI override. This precedes exact matching so an ambiguous
    # exact term such as "Anxiety" can resolve to the reviewed general concept.
    if key in overrides:
        cui = overrides[key]
        if cui2label.get(cui) != expected_label:
            raise ValueError(
                f"CUI override for {term!r} points to {cui!r}, which is "
                f"missing or is not labeled {expected_label!r}"
            )
        return hit([cui], "manual_cui_override", "high")

    # 2. Exact
    if key in norm2cuis:
        return hit(norm2cuis[key], "exact", "high")

    # 3. Forward alias (dataset term -> UMLS aliases)
    if key in forward:
        for alias_key in forward[key]:
            if alias_key in norm2cuis:
                return hit(norm2cuis[alias_key], f"manual_alias:{alias_key}", "high")

    # 4. Reverse alias — O(1) lookup (pre-built index)
    if key in reverse:
        umls_key = reverse[key]
        if umls_key in norm2cuis:
            return hit(norm2cuis[umls_key], f"manual_alias_reverse:{umls_key}", "high")

    # 5. Qualifier stripping (prefix + suffix)
    for stripped in strip_qualifiers(key):
        if stripped in norm2cuis:
            qualifier = key.replace(stripped, "").strip()
            return hit(norm2cuis[stripped], f"qualifier_strip:{qualifier}", "medium")

    # 6. Partial match (optional, lower confidence)
    if allow_partial:
        words = key.split()
        if len(words) >= 3:
            partial = " ".join(words[:3])
            if partial in norm2cuis:
                return hit(norm2cuis[partial], "partial_3words", "low")

    return empty


# ── Align all terms ────────────────────────────────────────────────────────────

def align_terms(
    terms: list[str],
    expected_label: str,
    norm2cuis: dict,
    forward: dict,
    reverse: dict,
    overrides: dict[str, str],
    cui2label: dict,
    cui2source: dict,
    cui2name: dict,
    allow_partial: bool,
) -> list[dict]:
    results = []
    for term in terms:
        r = match_term(term, expected_label, norm2cuis, forward, reverse, overrides,
                       cui2label, cui2source, allow_partial)
        r["dataset_term"]   = term
        r["kg_name"]        = cui2name.get(r["cui"], "") if r["matched"] else ""
        r["expected_label"] = expected_label
        results.append(r)
    return results


# ── Writers ────────────────────────────────────────────────────────────────────

def write_alignment_csv(path: str, results: list[dict]):
    fields = ["dataset_term", "matched", "cui", "kg_name",
              "method", "confidence", "note"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in fields})
    log.info("  ✓ %s", path)


def write_collision_review(path: str, dx_results: list, sx_results: list):
    rows = [r for r in dx_results + sx_results if len(r.get("all_cuis", [])) > 1]
    if not rows:
        log.info("  No collisions.")
        return
    fields = ["dataset_term", "expected_label", "all_cuis",
              "chosen_cui", "kg_name", "method", "confidence", "note"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({
                "dataset_term":   r["dataset_term"],
                "expected_label": r["expected_label"],
                "all_cuis":       "|".join(r["all_cuis"]),
                "chosen_cui":     r["cui"],
                "kg_name":        r["kg_name"],
                "method":         r["method"],
                "confidence":     r["confidence"],
                "note":           r["note"],
            })
    log.info("  ✓ %s  (%d collisions — review before experiments)", path, len(rows))


def write_unmatched_csv(path: str, dx_results: list, sx_results: list):
    unmatched = (
        [(r["dataset_term"], "Diagnosis") for r in dx_results if not r["matched"]] +
        [(r["dataset_term"], "Symptom")   for r in sx_results if not r["matched"]]
    )
    if not unmatched:
        log.info("  No unmatched terms ✓")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["term", "type", "suggested_cui", "notes", "umls_search_url"])
        for term, ttype in unmatched:
            url = ("https://uts.nlm.nih.gov/uts/umls/searchResults?"
                   f"searchString={term.replace(' ', '+')}")
            w.writerow([term, ttype, "", "Add to manual_synonyms.yaml", url])
    log.info("  ✓ %s  (%d unmatched)", path, len(unmatched))


def write_report(out_dir: str, dx_results: list, sx_results: list, allow_partial: bool):
    def counts(results):
        return {
            "matched": sum(1 for r in results if r["matched"]),
            "high":    sum(1 for r in results if r["confidence"] == "high"),
            "medium":  sum(1 for r in results if r["confidence"] == "medium"),
            "low":     sum(1 for r in results if r["confidence"] == "low"),
        }

    dc = counts(dx_results)
    sc = counts(sx_results)

    lines = [
        "═" * 65,
        "DATASET → UMLS ALIGNMENT REPORT",
        "═" * 65,
        f"  Partial match: {'ENABLED (debug)' if allow_partial else 'DISABLED'}",
        "",
        f"  Diagnoses : {dc['matched']}/{len(dx_results)}"
        f"  ({100*dc['matched']/len(dx_results):.1f}%)",
        f"    high={dc['high']}  medium={dc['medium']}  low={dc['low']}"
        f"  unmatched={len(dx_results)-dc['matched']}",
        "",
        f"  Symptoms  : {sc['matched']}/{len(sx_results)}"
        f"  ({100*sc['matched']/len(sx_results):.1f}%)",
        f"    high={sc['high']}  medium={sc['medium']}  low={sc['low']}"
        f"  unmatched={len(sx_results)-sc['matched']}",
        "",
        "─" * 65, "DIAGNOSIS DETAILS", "─" * 65,
    ]
    for r in dx_results:
        sym = "✓" if r["matched"] else "✗"
        lines.append(f"\n  {sym} {r['dataset_term']}")
        if r["matched"]:
            lines.append(f"      CUI={r['cui']}  [{r['confidence']}]  KG={r['kg_name']}")
            lines.append(f"      method: {r['method']}")
            if len(r.get("all_cuis", [])) > 1:
                lines.append(f"      COLLISION: {r['all_cuis']} -> {r['cui']}")
        else:
            lines.append("      NOT FOUND — add to manual_synonyms.yaml")

    lines += ["", "─" * 65, "SYMPTOM DETAILS", "─" * 65]
    for r in sx_results:
        sym = "✓" if r["matched"] else "✗"
        lines.append(f"\n  {sym} {r['dataset_term']}")
        if r["matched"]:
            lines.append(f"      CUI={r['cui']}  [{r['confidence']}]  KG={r['kg_name']}")
            lines.append(f"      method: {r['method']}")
            if len(r.get("all_cuis", [])) > 1:
                lines.append(f"      COLLISION: {r['all_cuis']} -> {r['cui']}")
        else:
            lines.append("      NOT FOUND — add to manual_synonyms.yaml")

    report = "\n".join(lines)
    print(report)
    path = os.path.join(out_dir, "alignment_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    log.info("  ✓ %s", path)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Step 2: Align benchmark terms to UMLS CUIs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/align_dataset_to_umls.py \\
      --data_dir  ../../data/symptom_diagnosis \\
      --nodes_csv output/nodes_strict.csv \\
      --norm2cuis output/norm2cuis_strict.json \\
      --synonyms  configs/manual_synonyms.yaml \\
      --cui_overrides configs/manual_cui_overrides.yaml \\
      --out_dir   output
        """,
    )
    ap.add_argument("--data_dir",  required=True, metavar="PATH",
                    help="Directory with split CSVs or single CSV file")
    ap.add_argument("--nodes_csv", required=True, metavar="PATH",
                    help="nodes_strict.csv from umls_extractor.py")
    ap.add_argument("--norm2cuis", required=True, metavar="PATH",
                    help="norm2cuis_strict.json from umls_extractor.py")
    ap.add_argument("--synonyms",  default="configs/manual_synonyms.yaml",
                    metavar="PATH", help="Manual synonyms YAML")
    ap.add_argument(
        "--cui_overrides",
        default="configs/manual_cui_overrides.yaml",
        metavar="PATH",
        help="Explicit term-to-CUI override YAML",
    )
    ap.add_argument("--out_dir",   default="output", metavar="DIR")
    ap.add_argument("--allow_partial", action="store_true",
                    help="Enable lower-confidence partial matching")
    args = ap.parse_args()

    if args.allow_partial:
        log.warning(
            "Partial matching ENABLED. Review all low-confidence matches "
            "before using the generated graph."
        )

    for path in [args.nodes_csv, args.norm2cuis]:
        if not os.path.exists(path):
            ap.error(f"File not found: {path}")

    os.makedirs(args.out_dir, exist_ok=True)

    log.info("═" * 55)
    log.info("DxSxKG Alignment")
    log.info("═" * 55)

    log.info("\n[1/4] Loading dataset terms ...")
    diagnoses, symptoms = load_dataset_terms(args.data_dir)
    log.info("  %d diagnoses, %d symptoms", len(diagnoses), len(symptoms))

    log.info("\n[2/4] Loading UMLS index ...")
    norm2cuis               = load_norm2cuis(args.norm2cuis)
    cui2label, cui2source, cui2name = load_node_index(args.nodes_csv)
    log.info("  %s normalised strings, %s nodes",
             f"{len(norm2cuis):,}", f"{len(cui2label):,}")

    log.info("\n[3/4] Loading reviewed terminology mappings ...")
    forward, reverse = load_manual_synonyms(args.synonyms)
    overrides = load_cui_overrides(args.cui_overrides)

    log.info("\n[4/4] Aligning ...")
    try:
        dx_results = align_terms(
            diagnoses, "Diagnosis", norm2cuis, forward, reverse, overrides,
            cui2label, cui2source, cui2name, args.allow_partial,
        )
        sx_results = align_terms(
            symptoms, "Symptom", norm2cuis, forward, reverse, overrides,
            cui2label, cui2source, cui2name, args.allow_partial,
        )
    except ValueError as exc:
        ap.error(str(exc))

    log.info("Writing output ...")
    write_alignment_csv(os.path.join(args.out_dir, "dx_alignment.csv"), dx_results)
    write_alignment_csv(os.path.join(args.out_dir, "sx_alignment.csv"), sx_results)
    write_collision_review(os.path.join(args.out_dir, "collision_review.csv"),
                           dx_results, sx_results)
    write_unmatched_csv(os.path.join(args.out_dir, "unmatched_terms.csv"),
                        dx_results, sx_results)
    write_report(args.out_dir, dx_results, sx_results, args.allow_partial)

    dx_pct = 100 * sum(1 for r in dx_results if r["matched"]) / len(dx_results)
    sx_pct = 100 * sum(1 for r in sx_results if r["matched"]) / len(sx_results)
    low    = sum(1 for r in dx_results + sx_results if r["confidence"] == "low")

    print()
    print("┌─────────────────────────────────────────────────────┐")
    print("│  ALIGNMENT COMPLETE                                 │")
    print("├─────────────────────────────────────────────────────┤")
    print(f"│  Diagnoses aligned : {dx_pct:>5.1f}%                        │")
    print(f"│  Symptoms aligned  : {sx_pct:>5.1f}%                        │")
    if low:
        print(f"│  Low-confidence    : {low:>5d}  manual review required  │")
    print("├─────────────────────────────────────────────────────┤")
    if dx_pct < 100 or sx_pct < 100:
        print("│  -> Add unmatched terms to manual_synonyms.yaml     │")
    else:
        print("│  -> 100% coverage. Ready for build_hybrid_dxsxkg.py │")
    print("└─────────────────────────────────────────────────────┘")


if __name__ == "__main__":
    main()
