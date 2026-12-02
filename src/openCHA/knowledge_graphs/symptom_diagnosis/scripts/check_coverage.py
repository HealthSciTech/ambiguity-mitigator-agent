#!/usr/bin/env python3
# =============================================================================
# check_coverage.py
# =============================================================================
#
# Validates that the built DxSxKG completely covers the benchmark dataset.
#
# Checks performed
# ────────────────
#  1. Diagnosis alignment      All benchmark diagnoses have a KG CUI
#  2. Symptom alignment        All benchmark symptoms have a KG CUI
#  3. Edge coverage            Every (dx, sx) pair in FULL_SYMPTOMS has
#                              a HAS_SYMPTOM edge in the KG
#  4. Critical edges           Disambiguation-critical edges verified
#                              (e.g. Cough present for pharyngitis, absent
#                              for strep — the key POMDP discriminator)
#  5. IS_A family coverage     Every indistinguishable diagnosis group has
#                              a qualifying IS_A ancestor for PARTIAL output
#  6. Duplicate CUI detection  Symptom strings that resolve to the same CUI
#                              (agent must deduplicate before Phase 1)
#
# Outputs
# ───────
#   Console report with pass/fail for each check
#   output/coverage_report.txt     Full text report
#   output/missing_edges.csv       Any (dx, sx) pairs missing a KG edge
#
# Usage
# ─────
# python scripts/check_coverage.py \
#     --kg_dir    output/kg \
#     --data      ../../data/symptom_diagnosis \
#     --dx_align  output/dx_alignment.csv \
#     --sx_align  output/sx_alignment.csv \
#     --out       output/coverage_report.txt
#
# --data accepts either a directory containing split CSVs or a single CSV file.
#
# =============================================================================

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

# ── Normalisation ──────────────────────────────────────────────────────────────

def normalise(s: str) -> str:
    """Lowercase, strip parenthetical qualifiers, collapse whitespace."""
    s = s.strip()
    if s.endswith(")") and "(" in s:
        base = s[: s.rfind("(")].strip()
        if base:
            s = base
    return " ".join(s.lower().split())


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_dataset(data: str, splits: list[str] | None = None) -> pd.DataFrame:
    """
    Load benchmark CSV(s).
    ``data`` may be a directory (containing train/val/test CSVs) or a file.
    """
    if os.path.isfile(data):
        return pd.read_csv(data)

    split_names = splits or ["train", "val", "test", "check"]
    split_files = [f"{name}_patient_dx_symptoms.csv" for name in split_names]
    dfs = [
        pd.read_csv(os.path.join(data, f))
        for f in split_files
        if os.path.exists(os.path.join(data, f))
    ]
    if not dfs:
        # Fallback: any *symptoms*.csv in the directory
        for f in sorted(os.listdir(data)):
            if f.endswith(".csv") and "symptoms" in f.lower():
                dfs.append(pd.read_csv(os.path.join(data, f)))
    if not dfs:
        raise FileNotFoundError(
            f"No symptom CSV files found in '{data}'.\n"
            "Pass --data as a directory with split CSVs or a single CSV path."
        )
    return pd.concat(dfs, ignore_index=True)


def load_alignment(path: str) -> dict[str, str]:
    """Load dataset term → CUI mappings exactly as produced by alignment."""
    result: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["matched"] == "True":
                cui = row["cui"]
                result[row["dataset_term"]]            = cui
                result[row["dataset_term"].lower()]    = cui
                result[normalise(row["dataset_term"])] = cui

    return result


def load_kg_edges(kg_dir: str) -> set[tuple[str, str]]:
    """Load HAS_SYMPTOM edges from the built KG directory."""
    path = os.path.join(kg_dir, "kg_has_symptom.csv")
    edges: set[tuple[str, str]] = set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            edges.add((row["src_cui"], row["dst_cui"]))
    return edges


def load_kg_nodes(kg_dir: str) -> set[str]:
    """Return all CUIs present in the built KG."""
    path = os.path.join(kg_dir, "kg_nodes.csv")
    with open(path, newline="", encoding="utf-8") as f:
        return {row["cui"] for row in csv.DictReader(f)}


def load_isa(kg_dir: str) -> dict[str, set[str]]:
    """
    Build transitive IS_A ancestor map from kg_isa.csv.
    Returns child_cui → set of all ancestor CUIs.
    """
    path = os.path.join(kg_dir, "kg_isa.csv")
    direct: dict[str, set[str]] = defaultdict(set)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            direct[row["child_cui"]].add(row["parent_cui"])

    # Transitive closure (2 hops, matching how IS_A was built)
    result: dict[str, set[str]] = {}
    for child in direct:
        anc = set(direct[child])
        for parent in list(direct[child]):
            anc.update(direct.get(parent, set()))
        result[child] = anc
    return result


def parse_list(raw) -> list[str]:
    if pd.isna(raw):
        return []
    try:
        return [s.strip() for s in ast.literal_eval(str(raw))]
    except Exception:
        return []


def resolve_cui(term: str, alignment: dict[str, str]) -> str | None:
    return (
        alignment.get(term)
        or alignment.get(term.lower())
        or alignment.get(normalise(term))
    )


# ── Report helpers ─────────────────────────────────────────────────────────────

SEP   = "─" * 68
SEP_B = "═" * 68
TICK  = "✓"
CROSS = "✗"
WARN  = "⚠"


def section(title: str, lines: list[str]):
    lines += ["", SEP, f"  {title}", SEP]


# ── Checks ─────────────────────────────────────────────────────────────────────

def check_1_diagnosis_alignment(
    df: pd.DataFrame,
    dx_align: dict[str, str],
    kg_nodes: set[str],
    lines: list[str],
) -> tuple[list[str], list[str]]:
    section("1. DIAGNOSIS ALIGNMENT", lines)

    diagnoses = sorted(df["PATHOLOGY"].dropna().unique())
    counts    = df["PATHOLOGY"].value_counts().to_dict()

    matched, unmatched = [], []
    for dx in diagnoses:
        cui = dx_align.get(dx)
        if cui and cui in kg_nodes:
            matched.append(dx)
            lines.append(
                f"  {TICK}  {dx:<55} n={counts.get(dx, 0):>4}  {cui}"
            )
        else:
            unmatched.append(dx)
            reason = "no CUI" if not cui else "CUI not in KG"
            lines.append(
                f"  {CROSS}  {dx:<55} n={counts.get(dx, 0):>4}  [{reason}]"
            )

    lines.append(
        f"\n  {len(matched)}/{len(diagnoses)} aligned"
        + (" ✓" if not unmatched else f"  — {len(unmatched)} missing")
    )
    return matched, unmatched


def check_2_symptom_alignment(
    df: pd.DataFrame,
    sx_align: dict[str, str],
    kg_nodes: set[str],
    lines: list[str],
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    section("2. SYMPTOM ALIGNMENT", lines)

    # Collect all unique symptom strings from all columns
    all_sx: set[str] = set()
    for col in ["FULL_SYMPTOMS", "REMAINING_SYMPTOMS", "REMOVED_SYMPTOMS"]:
        if col in df.columns:
            for _, row in df.iterrows():
                all_sx.update(parse_list(row[col]))

    # Group by resolved CUI
    cui_to_strings: dict[str, list[str]] = defaultdict(list)
    matched, unmatched = [], []
    for sx in sorted(all_sx):
        cui = resolve_cui(sx, sx_align)
        if cui and cui in kg_nodes:
            matched.append(sx)
            cui_to_strings[cui].append(sx)
        else:
            unmatched.append(sx)

    duplicates = {
        cui: strings
        for cui, strings in cui_to_strings.items()
        if len(strings) > 1
    }

    for sx in unmatched:
        lines.append(f"  {CROSS}  '{sx}'  — no CUI or CUI not in KG")

    lines.append(
        f"\n  {len(matched)}/{len(all_sx)} strings aligned → "
        f"{len(cui_to_strings)} unique CUIs"
        + (" ✓" if not unmatched else f"  — {len(unmatched)} unmatched")
    )
    if duplicates:
        lines.append(
            f"  {WARN}  {len(duplicates)} duplicate CUIs (same concept, "
            "different strings — agent will deduplicate by CUI before Phase 1)"
        )

    return matched, unmatched, duplicates


def check_3_edge_coverage(
    df: pd.DataFrame,
    dx_align: dict[str, str],
    sx_align: dict[str, str],
    kg_edges: set[tuple[str, str]],
    lines: list[str],
) -> tuple[list[dict], int]:
    section("3. EDGE COVERAGE  [(dx, sx) pairs in FULL_SYMPTOMS]", lines)

    # Build complete required set from FULL_SYMPTOMS
    required: dict[tuple[str, str], None] = {}
    sx_per_dx: dict[str, set[str]] = defaultdict(set)
    for _, row in df.iterrows():
        dx = row["PATHOLOGY"]
        for sx in parse_list(row.get("FULL_SYMPTOMS", float("nan"))):
            required[(dx, sx)] = None
            sx_per_dx[dx].add(sx)

    covered, missing = [], []
    for dx, sx in sorted(required.keys()):
        dx_cui = dx_align.get(dx)
        sx_cui = resolve_cui(sx, sx_align)
        if not dx_cui:
            missing.append({"dx": dx, "dx_cui": "—", "sx": sx, "sx_cui": "—",
                            "reason": "dx not aligned"})
        elif not sx_cui:
            missing.append({"dx": dx, "dx_cui": dx_cui, "sx": sx, "sx_cui": "—",
                            "reason": "sx not aligned"})
        elif (dx_cui, sx_cui) not in kg_edges:
            missing.append({"dx": dx, "dx_cui": dx_cui, "sx": sx, "sx_cui": sx_cui,
                            "reason": "edge missing from KG"})
        else:
            covered.append((dx, sx))

    total = len(required)
    pct   = 100 * len(covered) / total

    lines.append(
        f"\n  Covered : {len(covered):>4} / {total}  ({pct:.1f}%)"
        + (" ✓" if not missing else f"  — {len(missing)} missing")
    )

    if missing:
        by_reason: dict[str, list] = defaultdict(list)
        for m in missing:
            by_reason[m["reason"]].append(m)
        for reason, items in by_reason.items():
            lines.append(f"\n  [{reason}]  ({len(items)})")
            for m in items:
                lines.append(f"    {CROSS}  {m['dx']:<45} → {m['sx']}")

    # Per-diagnosis table
    lines.append("\n  Per-diagnosis:")
    for dx in sorted(sx_per_dx.keys()):
        n_sx   = len(sx_per_dx[dx])
        n_miss = sum(1 for m in missing if m["dx"] == dx)
        n_ok   = n_sx - n_miss
        pct_dx = 100 * n_ok / n_sx
        sym = TICK if n_miss == 0 else WARN
        lines.append(
            f"  {sym}  {dx:<52} {n_ok}/{n_sx} = {pct_dx:.0f}%"
        )

    return missing, total


def check_4_critical_edges(
    dx_align: dict[str, str],
    sx_align: dict[str, str],
    kg_edges: set[tuple[str, str]],
    lines: list[str],
) -> bool:
    section("4. CRITICAL DISAMBIGUATION EDGES", lines)

    checks = [
        # (description, dx_term, sx_term, must_exist)
        ("Cough IN   Acute viral pharyngitis  [distinguishes from Strep]",
         "Acute viral pharyngitis",    "Cough", True),
        ("Cough NOT IN Streptococcal sore throat  [key POMDP discriminator]",
         "Streptococcal sore throat",  "Cough", False),
        ("Swollen Tonsils IN Streptococcal sore throat",
         "Streptococcal sore throat",  "Swollen Tonsils", True),
        ("Decreased Communication IN Alzheimer's disease",
         "Alzheimer's disease",        "Decreased Communication", True),
    ]

    all_ok = True
    for desc, dx_term, sx_term, must_exist in checks:
        dx_cui = dx_align.get(dx_term)
        sx_cui = resolve_cui(sx_term, sx_align)
        if not dx_cui or not sx_cui:
            all_ok = False
            lines.append(f"  {WARN}  {desc}")
            lines.append(f"      CUI not resolved  (dx={dx_cui}, sx={sx_cui})")
            continue
        in_kg = (dx_cui, sx_cui) in kg_edges
        ok     = in_kg == must_exist
        if not ok:
            all_ok = False
        expected = "EXISTS" if must_exist else "ABSENT"
        actual   = "EXISTS" if in_kg    else "ABSENT"
        sym = TICK if ok else CROSS
        lines.append(
            f"  {sym}  {desc}"
            + ("" if ok else f"\n      expected={expected}, actual={actual}")
        )

    if all_ok:
        lines.append(f"\n  All critical edges correct {TICK}")
    return all_ok


def check_5_isa_families(
    dx_align: dict[str, str],
    isa_ancestors: dict[str, set[str]],
    lines: list[str],
) -> bool:
    section("5. IS_A FAMILY COVERAGE  [for PARTIAL output]", lines)
    lines.append(
        "  Each indistinguishable group needs ≥ ceil(n/2) members "
        "to share an IS_A ancestor.\n"
    )

    benchmark_cuis = set(dx_align.values())

    groups = {
        "Sinusitis family (symptom-identical)": [
            "Viral sinusitis", "Acute bacterial sinusitis", "Sinusitis",
        ],
        "Pharyngitis family (1-edge diff: Cough)": [
            "Acute viral pharyngitis", "Streptococcal sore throat",
        ],
        "Alzheimer family (symptom-identical)": [
            "Alzheimer's disease", "Familial Alzheimer's disease of early onset",
        ],
        "UTI family (symptom-identical)": [
            "Acute infective cystitis", "Recurrent urinary tract infection",
        ],
        "Allergic rhinitis family (near-identical)": [
            "Perennial allergic rhinitis", "Seasonal allergic rhinitis",
            "Perennial allergic rhinitis with seasonal variation",
        ],
        "Dermatitis family (symptom-identical)": [
            "Atopic dermatitis", "Contact dermatitis",
        ],
        "Resp. obstructive group (symptom-identical)": [
            "Chronic obstructive bronchitis", "Pulmonary emphysema",
        ],
        "Osteoarthritis group (symptom-identical)": [
            "Localized  primary osteoarthritis of the hand",
            "Osteoarthritis of hip",
            "Osteoarthritis of knee",
        ],
    }

    all_ok = True
    for group_name, members in groups.items():
        n         = len(members)
        threshold = math.ceil(n / 2)
        cuis      = [dx_align.get(m) for m in members if dx_align.get(m)]

        if len(cuis) < n:
            all_ok = False
            lines.append(f"  {WARN}  {group_name}: some CUIs not aligned")
            continue

        # Count ancestors shared across members (exclude benchmark dx CUIs)
        counter: dict[str, int] = defaultdict(int)
        for cui in cuis:
            for anc in isa_ancestors.get(cui, set()):
                if anc not in benchmark_cuis:
                    counter[anc] += 1

        qualifying = [(a, c) for a, c in counter.items() if c >= threshold]
        if not qualifying:
            all_ok = False
        sym = TICK if qualifying else CROSS
        lines.append(
            f"  {sym}  {group_name:<52} "
            f"threshold={threshold}/{n}  "
            f"qualifying ancestors={len(qualifying)}"
        )

    lines.append("")
    return all_ok


def check_6_duplicate_cuis(
    duplicates: dict[str, list[str]],
    lines: list[str],
):
    section("6. DUPLICATE CUI DETECTION  [agent deduplicates before Phase 1]", lines)
    if not duplicates:
        lines.append(f"  None — all symptom strings map to distinct CUIs {TICK}")
        return
    lines.append(
        f"  {len(duplicates)} CUIs map to multiple symptom strings.\n"
        "  The data loader must deduplicate by CUI so the agent does not\n"
        "  ask about the same clinical concept twice.\n"
    )
    for cui, strings in sorted(duplicates.items()):
        lines.append(f"  CUI={cui}")
        for s in strings:
            lines.append(f"    ← '{s}'")


# ── Summary ────────────────────────────────────────────────────────────────────

def print_summary(
    unmatched_dx: list[str],
    unmatched_sx: list[str],
    missing_edges: list[dict],
    duplicates: dict[str, list[str]],
    dx_total: int,
    sx_total: int,
    edge_total: int,
    critical_ok: bool,
    isa_ok: bool,
    lines: list[str],
):
    section("SUMMARY", lines)
    dx_ok = not unmatched_dx
    sx_ok = not unmatched_sx
    ed_ok = not missing_edges

    def row(label: str, ok: bool, detail: str = ""):
        sym = TICK if ok else CROSS
        return f"  {sym}  {label:<40} {detail}"

    lines += [
        row("Diagnosis alignment",
            dx_ok,
            f"{dx_total - len(unmatched_dx)}/{dx_total}"),
        row("Symptom alignment",
            sx_ok,
            f"{sx_total - len(unmatched_sx)}/{sx_total}"),
        row(f"Edge coverage ({edge_total} pairs)",
            ed_ok,
            (
                f"{edge_total}/{edge_total}"
                if ed_ok
                else f"{edge_total - len(missing_edges)}/{edge_total}"
            )),
        row("Critical disambiguation edges",
            critical_ok,
            "all correct" if critical_ok else "one or more checks failed"),
        row("IS_A family coverage",
            isa_ok,
            "all groups covered" if isa_ok else "one or more groups failed"),
        row("Duplicate CUI awareness",
            True,
            f"{len(duplicates)} CUIs to deduplicate"),
    ]

    lines.append("")
    if dx_ok and sx_ok and ed_ok and critical_ok and isa_ok:
        lines.append(
            "  KG fully covers the selected dataset split(s). "
            "Coverage checks passed. ✓"
        )
    else:
        lines.append("  Action items:")
        if unmatched_dx:
            lines.append(f"    {CROSS} Add {len(unmatched_dx)} diagnoses to manual_synonyms.yaml")
        if unmatched_sx:
            for sx in unmatched_sx:
                lines.append(f"    {CROSS} Add alias for '{sx}' → re-run alignment")
        if missing_edges:
            lines.append(
                f"    {CROSS} Review {len(missing_edges)} missing edges — "
                "add only with UMLS or construction-split support"
            )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Validate DxSxKG coverage against the benchmark dataset. "
            "Run after build_dxsxkg.py."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Check against all splits
  python scripts/check_coverage.py \\
      --kg_dir   output/kg \\
      --data     ../../data/symptom_diagnosis \\
      --splits   train val \\
      --dx_align output/dx_alignment.csv \\
      --sx_align output/sx_alignment.csv

  # Check a single CSV file
  python scripts/check_coverage.py \\
      --kg_dir   output/kg \\
      --data     ../../data/symptom_diagnosis/test_patient_dx_symptoms.csv \\
      --dx_align output/dx_alignment.csv \\
      --sx_align output/sx_alignment.csv
        """,
    )
    ap.add_argument("--kg_dir",   required=True, metavar="DIR",
                    help="Directory containing built KG CSV files (from build_dxsxkg.py)")
    ap.add_argument("--data",     required=True, metavar="PATH",
                    help="Data directory or single CSV file")
    ap.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test", "check"],
        help=(
            "Dataset splits to load when --data is a directory "
            "(default: all available splits)"
        ),
    )
    ap.add_argument("--dx_align", required=True, metavar="PATH",
                    help="dx_alignment.csv")
    ap.add_argument("--sx_align", required=True, metavar="PATH",
                    help="sx_alignment.csv")
    ap.add_argument("--out",      default="output/coverage_report.txt",
                    metavar="PATH",
                    help="Output report path (default: output/coverage_report.txt)")
    ap.add_argument("--missing_csv", default="output/missing_edges.csv",
                    metavar="PATH",
                    help="CSV of missing (dx, sx) pairs (default: output/missing_edges.csv)")
    args = ap.parse_args()

    # Validate paths
    for path in [args.kg_dir, args.dx_align, args.sx_align]:
        if not os.path.exists(path):
            print(f"Error: path not found: {path}", file=sys.stderr)
            sys.exit(1)

    print("Loading data ...")
    df           = load_dataset(args.data, args.splits)
    dx_align     = load_alignment(args.dx_align)
    sx_align     = load_alignment(args.sx_align)
    kg_edges     = load_kg_edges(args.kg_dir)
    kg_nodes     = load_kg_nodes(args.kg_dir)
    isa_ancestors = load_isa(args.kg_dir)

    print(
        f"  Dataset: {len(df):,} rows  │  "
        f"KG: {len(kg_nodes):,} nodes, {len(kg_edges):,} edges  │  "
        f"IS_A: {len(isa_ancestors):,} CUIs with ancestors"
    )

    lines = [
        SEP_B,
        "  DxSxKG COVERAGE REPORT",
        SEP_B,
        f"  Dataset      : {len(df):,} rows",
        f"  KG nodes     : {len(kg_nodes):,}",
        f"  KG edges     : {len(kg_edges):,}",
        f"  IS_A CUIs    : {len(isa_ancestors):,}",
    ]

    matched_dx, unmatched_dx = check_1_diagnosis_alignment(
        df, dx_align, kg_nodes, lines
    )
    matched_sx, unmatched_sx, duplicates = check_2_symptom_alignment(
        df, sx_align, kg_nodes, lines
    )
    missing_edges, edge_total = check_3_edge_coverage(
        df, dx_align, sx_align, kg_edges, lines
    )
    critical_ok = check_4_critical_edges(dx_align, sx_align, kg_edges, lines)
    isa_ok = check_5_isa_families(dx_align, isa_ancestors, lines)
    check_6_duplicate_cuis(duplicates, lines)
    print_summary(
        unmatched_dx,
        unmatched_sx,
        missing_edges,
        duplicates,
        len(matched_dx) + len(unmatched_dx),
        len(matched_sx) + len(unmatched_sx),
        edge_total,
        critical_ok,
        isa_ok,
        lines,
    )
    lines.append(SEP_B)

    report = "\n".join(lines)
    print("\n" + report)

    # Save report
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport → {args.out}")

    # Save missing edges CSV
    if missing_edges:
        os.makedirs(os.path.dirname(args.missing_csv) or ".", exist_ok=True)
        with open(args.missing_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f, fieldnames=["dx", "dx_cui", "sx", "sx_cui", "reason"]
            )
            w.writeheader()
            w.writerows(missing_edges)
        print(f"Missing edges → {args.missing_csv}")

    if unmatched_dx or unmatched_sx or missing_edges or not critical_ok or not isa_ok:
        sys.exit(1)   # Non-zero exit so CI pipelines catch failures


if __name__ == "__main__":
    main()
