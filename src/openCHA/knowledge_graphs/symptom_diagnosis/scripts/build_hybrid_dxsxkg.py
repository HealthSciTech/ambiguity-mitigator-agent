#!/usr/bin/env python3
# =============================================================================
# build_hybrid_dxsxkg.py
# =============================================================================
#
# Historical development utility; not part of the reported DxSxKG build.
# It combines UMLS edges with benchmark co-occurrence counts to produce an
# alternative hybrid edge file. The manuscript graph uses edges_strict.csv
# from umls_extractor.py and does not use this output.
#
# What "hybrid" means
# ─────────────────────────────────────────────────────────────────────────────
#  Every (dx_cui, sx_cui) pair gets two provenance flags:
#    has_umls_support    — the edge exists in UMLS MRREL
#    has_dataset_support — the pair co-occurs in train/val FULL_SYMPTOMS
#
#  An edge is included if it has EITHER type of support.
#  Edges with BOTH are the strongest — clinically grounded AND observed.
#  Dataset-only edges cover Synthea simulation artifacts not in UMLS.
#
# Output columns (edges_hybrid_trainval.csv)
# ─────────────────────────────────────────────────────────────────────────────
#  src_cui, dst_cui, type,
#  has_umls_support, umls_rel, umls_rel_attr, umls_source_vocab, umls_direction,
#  has_dataset_support, train_support, val_support, total_support
#
# Pipeline position
# ─────────────────────────────────────────────────────────────────────────────
#  umls_extractor.py          ->  nodes_strict.csv, edges_strict.csv
#  align_dataset_to_umls.py   ->  dx_alignment.csv, sx_alignment.csv
#  build_hybrid_dxsxkg.py     ->  edges_hybrid_trainval.csv   <- here
#  build_dx_hierarchy.py      ->  isa_edges.csv
#  filter_isa_edges.py        ->  isa_edges_filtered.csv
#  build_dxsxkg.py            ->  output/kg/ only when this historical
#                                  alternative is explicitly selected
#  check_coverage.py          ->  coverage_report.txt
#  import_to_neo4j.py         ->  Neo4j graph
#
# Usage
# ─────────────────────────────────────────────────────────────────────────────
#  python scripts/build_hybrid_dxsxkg.py \
#      --data_dir     ../../data/symptom_diagnosis \
#      --edges_csv    output/edges_strict.csv \
#      --dx_alignment output/dx_alignment.csv \
#      --sx_alignment output/sx_alignment.csv \
#      --out_dir      output
#
# =============================================================================

from __future__ import annotations

import argparse
import ast
import csv
import logging
import os
import sys
from collections import defaultdict

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Normalisation ──────────────────────────────────────────────────────────────
# Must be identical to umls_extractor.py and align_dataset_to_umls.py.

def normalise(s: str) -> str:
    if not s:
        return ""
    s = s.strip()
    if s.endswith(")") and "(" in s:
        base = s[:s.rfind("(")].strip()
        if base:
            s = base
    return " ".join(s.lower().split())


# ── Loaders ────────────────────────────────────────────────────────────────────

def load_alignment(path: str) -> dict[str, str]:
    """dataset_term -> cui (matched only, all case variants indexed)."""
    result: dict[str, str] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["matched"] == "True":
                cui  = row["cui"]
                term = row["dataset_term"]
                result[term]            = cui
                result[term.lower()]    = cui
                result[normalise(term)] = cui
    return result


def load_umls_edges(edges_csv: str) -> dict[tuple[str, str], dict]:
    """
    Load edges_strict.csv from umls_extractor.py.
    Returns {(src_cui, dst_cui): edge_dict}.
    Column names from the fixed umls_extractor.py:
      src_cui, dst_cui, type, has_umls_support,
      umls_rel, umls_rel_attr, umls_source_vocab, umls_direction
    """
    edges: dict[tuple[str, str], dict] = {}
    with open(edges_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["src_cui"], row["dst_cui"])
            edges[key] = row
    log.info("  Loaded %s UMLS edges", f"{len(edges):,}")
    return edges


def load_dataset(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load train and val splits separately so we can track support counts.
    data_dir can be a directory or a single CSV file.
    """
    if os.path.isfile(data_dir):
        df = pd.read_csv(data_dir)
        return df, pd.DataFrame()

    train_path = os.path.join(data_dir, "train_patient_dx_symptoms.csv")
    val_path   = os.path.join(data_dir, "val_patient_dx_symptoms.csv")

    train_df = pd.read_csv(train_path) if os.path.exists(train_path) else pd.DataFrame()
    val_df   = pd.read_csv(val_path)   if os.path.exists(val_path)   else pd.DataFrame()

    if train_df.empty and val_df.empty:
        # Fallback: use any available CSV
        for fname in sorted(os.listdir(data_dir)):
            if fname.endswith(".csv") and "symptoms" in fname.lower():
                df = pd.read_csv(os.path.join(data_dir, fname))
                log.warning("  Using fallback file: %s", fname)
                return df, pd.DataFrame()
        log.error("No symptom CSV files found in: %s", data_dir)
        sys.exit(1)

    log.info(
        "  Train: %s rows | Val: %s rows",
        f"{len(train_df):,}" if not train_df.empty else "0",
        f"{len(val_df):,}"   if not val_df.empty   else "0",
    )
    return train_df, val_df


def count_cooccurrences(
    df: pd.DataFrame,
    dx_align: dict[str, str],
    sx_align: dict[str, str],
) -> dict[tuple[str, str], int]:
    """
    Count how many times each (dx_cui, sx_cui) pair co-occurs
    in the FULL_SYMPTOMS column of a given dataframe.
    """
    counts: dict[tuple[str, str], int] = defaultdict(int)
    if df.empty or "PATHOLOGY" not in df.columns:
        return counts

    for _, row in df.iterrows():
        dx_term = str(row.get("PATHOLOGY", "")).strip()
        dx_cui  = dx_align.get(dx_term)
        if not dx_cui:
            continue

        raw_sx = row.get("FULL_SYMPTOMS", float("nan"))
        if pd.isna(raw_sx):
            continue
        try:
            sx_list = ast.literal_eval(str(raw_sx))
        except Exception:
            continue

        for sx_term in sx_list:
            sx_term = str(sx_term).strip()
            sx_cui  = (
                sx_align.get(sx_term)
                or sx_align.get(sx_term.lower())
                or sx_align.get(normalise(sx_term))
            )
            if sx_cui:
                counts[(dx_cui, sx_cui)] += 1

    return counts


# ── Merge ──────────────────────────────────────────────────────────────────────

def build_hybrid_edges(
    umls_edges:    dict[tuple[str, str], dict],
    train_counts:  dict[tuple[str, str], int],
    val_counts:    dict[tuple[str, str], int],
) -> list[dict]:
    """
    Merge UMLS edges and dataset co-occurrence counts into one edge list.

    Priority: UMLS edges are the base.  Dataset-only edges are added on top.
    Each edge records both provenance flags independently.
    """
    # All unique (src, dst) pairs across both sources
    all_pairs: set[tuple[str, str]] = set(umls_edges.keys())
    all_pairs.update(train_counts.keys())
    all_pairs.update(val_counts.keys())

    result: list[dict] = []

    for pair in sorted(all_pairs):
        src_cui, dst_cui = pair

        train_sup = train_counts.get(pair, 0)
        val_sup   = val_counts.get(pair, 0)
        total_sup = train_sup + val_sup
        has_dataset = train_sup > 0 or val_sup > 0

        if pair in umls_edges:
            umls_row = umls_edges[pair]
            edge = {
                "src_cui":           src_cui,
                "dst_cui":           dst_cui,
                "type":              "HAS_SYMPTOM",
                "has_umls_support":  "True",
                "umls_rel":          umls_row.get("umls_rel", ""),
                "umls_rel_attr":     umls_row.get("umls_rel_attr", ""),
                "umls_source_vocab": umls_row.get("umls_source_vocab", ""),
                "umls_direction":    umls_row.get("umls_direction", ""),
                "has_dataset_support": "True" if has_dataset else "False",
                "train_support":     str(train_sup),
                "val_support":       str(val_sup),
                "total_support":     str(total_sup),
            }
        else:
            # Dataset-only edge (Synthea artifact not in UMLS)
            edge = {
                "src_cui":           src_cui,
                "dst_cui":           dst_cui,
                "type":              "HAS_SYMPTOM",
                "has_umls_support":  "False",
                "umls_rel":          "",
                "umls_rel_attr":     "",
                "umls_source_vocab": "",
                "umls_direction":    "",
                "has_dataset_support": "True",
                "train_support":     str(train_sup),
                "val_support":       str(val_sup),
                "total_support":     str(total_sup),
            }

        result.append(edge)

    return result


# ── Writer ─────────────────────────────────────────────────────────────────────

EDGE_FIELDS = [
    "src_cui", "dst_cui", "type",
    "has_umls_support",
    "umls_rel", "umls_rel_attr", "umls_source_vocab", "umls_direction",
    "has_dataset_support",
    "train_support", "val_support", "total_support",
]


def write_edges(path: str, edges: list[dict]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EDGE_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(edges)
    log.info("  ✓ %s  (%s edges)", path, f"{len(edges):,}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Step 3: Build hybrid UMLS + dataset HAS_SYMPTOM edges.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/build_hybrid_dxsxkg.py \\
      --data_dir     ../../data/symptom_diagnosis \\
      --edges_csv    output/edges_strict.csv \\
      --dx_alignment output/dx_alignment.csv \\
      --sx_alignment output/sx_alignment.csv \\
      --out_dir      output
        """,
    )
    ap.add_argument("--data_dir",     required=True, metavar="PATH",
                    help="Directory with train/val split CSVs, or single CSV file")
    ap.add_argument("--edges_csv",    required=True, metavar="PATH",
                    help="edges_strict.csv from umls_extractor.py")
    ap.add_argument("--dx_alignment", required=True, metavar="PATH",
                    help="dx_alignment.csv from align_dataset_to_umls.py")
    ap.add_argument("--sx_alignment", required=True, metavar="PATH",
                    help="sx_alignment.csv from align_dataset_to_umls.py")
    ap.add_argument("--out_dir",      default="output", metavar="DIR",
                    help="Output directory (default: output)")
    args = ap.parse_args()

    for path in [args.edges_csv, args.dx_alignment, args.sx_alignment]:
        if not os.path.exists(path):
            ap.error(f"File not found: {path}")

    os.makedirs(args.out_dir, exist_ok=True)

    log.info("═" * 55)
    log.info("DxSxKG Hybrid Edge Builder")
    log.info("═" * 55)

    # ── Load inputs ────────────────────────────────────────────────────────────
    log.info("\n[1/4] Loading UMLS edges ...")
    umls_edges = load_umls_edges(args.edges_csv)

    log.info("\n[2/4] Loading alignments ...")
    dx_align = load_alignment(args.dx_alignment)
    sx_align = load_alignment(args.sx_alignment)
    log.info("  %d dx terms, %d sx terms aligned", len(dx_align), len(sx_align))

    log.info("\n[3/4] Counting dataset co-occurrences ...")
    train_df, val_df = load_dataset(args.data_dir)
    train_counts = count_cooccurrences(train_df, dx_align, sx_align)
    val_counts   = count_cooccurrences(val_df,   dx_align, sx_align)
    log.info(
        "  Train pairs: %s | Val pairs: %s",
        f"{len(train_counts):,}", f"{len(val_counts):,}",
    )

    # ── Merge ──────────────────────────────────────────────────────────────────
    log.info("\n[4/4] Building hybrid edge list ...")
    edges = build_hybrid_edges(umls_edges, train_counts, val_counts)

    # Summary breakdown
    n_umls    = sum(1 for e in edges if e["has_umls_support"]    == "True")
    n_dataset = sum(1 for e in edges if e["has_dataset_support"] == "True")
    n_both    = sum(1 for e in edges if e["has_umls_support"] == "True"
                                     and e["has_dataset_support"] == "True")
    n_ds_only = sum(1 for e in edges if e["has_umls_support"] == "False")

    # ── Write ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(args.out_dir, "edges_hybrid_trainval.csv")
    write_edges(out_path, edges)

    print()
    print("┌─────────────────────────────────────────────────────┐")
    print("│  HYBRID EDGE BUILD COMPLETE                         │")
    print("├─────────────────────────────────────────────────────┤")
    print(f"│  Total HAS_SYMPTOM edges    : {len(edges):>10,}          │")
    print(f"│    UMLS-supported           : {n_umls:>10,}          │")
    print(f"│    Dataset-supported        : {n_dataset:>10,}          │")
    print(f"│    Both (UMLS + dataset)    : {n_both:>10,}          │")
    print(f"│    Dataset-only (no UMLS)   : {n_ds_only:>10,}          │")
    print("├─────────────────────────────────────────────────────┤")
    print("│  Next step: python scripts/build_dx_hierarchy.py ...│")
    print("└─────────────────────────────────────────────────────┘")


if __name__ == "__main__":
    main()
