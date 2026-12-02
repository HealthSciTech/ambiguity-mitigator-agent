#!/usr/bin/env python3
# =============================================================================
# build_dx_hierarchy.py
# =============================================================================
#
# Step 4 of the DxSxKG build pipeline.
# Extracts IS_A (parent-child) edges from UMLS MRREL for the aligned benchmark
# diagnosis CUIs, then writes them to isa_edges.csv for the next step
# (filter_isa_edges.py).
#
# The IS_A hierarchy enables a PARTIAL output:
# when the POMDP cannot narrow to a single diagnosis, it identifies the
# smallest clinical family shared by the remaining candidates.
#
# IS_A edges come from UMLS rather than benchmark co-occurrence data.
#
# Pipeline position
# ─────────────────────────────────────────────────────────────────────────────
#  umls_extractor.py          ->  nodes_strict.csv, edges_strict.csv
#  align_dataset_to_umls.py   ->  dx_alignment.csv, sx_alignment.csv
#  build_dx_hierarchy.py      ->  isa_edges.csv                <- here
#  filter_isa_edges.py        ->  isa_edges_filtered.csv
#  build_dxsxkg.py            ->  output/kg/
#  check_coverage.py          ->  coverage_report.txt
#  import_to_neo4j.py         ->  Neo4j graph
#
# NOTE: This script only writes isa_edges.csv.
#       Neo4j import is handled by import_to_neo4j.py (Step 8).
#       Do NOT pass --neo4j_pass here — it is ignored.
#
# Usage
# ─────────────────────────────────────────────────────────────────────────────
#  python scripts/build_dx_hierarchy.py \
#      --mrrel        sources/umls/MRREL.RRF \
#      --dx_alignment output/dx_alignment.csv \
#      --nodes_csv    output/nodes_strict.csv \
#      --out_dir      output \
#      --max_hops     2
#
# =============================================================================

from __future__ import annotations

import argparse
import csv
import logging
import os
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── MRREL column indices (0-based) ─────────────────────────────────────────────
# CUI1|AUI1|STYPE1|REL|CUI2|AUI2|STYPE2|RELA|RUI|SRUI|SAB|SL|RG|DIR|SUPPRESS|CVF
#  0    1     2     3    4    5     6     7    8    9   10  11  12  13    14    15

_MRREL_CUI1     = 0
_MRREL_REL      = 3
_MRREL_CUI2     = 4
_MRREL_SUPPRESS = 14
_MRREL_MINCOLS  = 15

# ── IS_A relation types ────────────────────────────────────────────────────────
#
# REL values in MRREL that express IS_A (child → parent direction):
#   PAR = "has parent"   — CUI1 IS_A CUI2
#   RB  = "broader than" — CUI1 IS_A CUI2
#
# Note: RELA (fine-grained) is NOT used here because IS_A is encoded
# at the REL level in MRREL. The RELA field for PAR rows is typically
# empty or "isa" — we do not need to filter on it.

ISA_RELTYPES = {"PAR", "RB"}


# ── Loaders ────────────────────────────────────────────────────────────────────

def load_dx_cuis(dx_alignment_csv: str) -> set[str]:
    """Return the set of CUIs for the aligned benchmark diagnoses."""
    cuis: set[str] = set()
    with open(dx_alignment_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["matched"] == "True":
                cuis.add(row["cui"])
    log.info("  Loaded %d benchmark diagnosis CUIs", len(cuis))
    return cuis


def load_all_kg_cuis(nodes_csv: str) -> set[str]:
    """Return all CUIs present in nodes_strict.csv."""
    cuis: set[str] = set()
    with open(nodes_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cuis.add(row["cui"])
    log.info("  Loaded %s KG CUIs from nodes_strict.csv", f"{len(cuis):,}")
    return cuis


def load_cui_names(nodes_csv: str) -> dict[str, str]:
    """Return {cui: preferred_name} for output labels."""
    names: dict[str, str] = {}
    with open(nodes_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            names[row["cui"]] = row["name"]
    return names


# ── IS_A extraction ────────────────────────────────────────────────────────────

def extract_isa_edges(
    mrrel_path: str,
    seed_cuis: set[str],
    all_kg_cuis: set[str],
    max_hops: int,
) -> list[tuple[str, str]]:
    """
    BFS upward from seed_cuis through IS_A edges in MRREL.

    Only edges where BOTH endpoints are in all_kg_cuis are kept,
    so we never introduce orphan (dangling) nodes.

    Suppressed MRREL rows (SUPPRESS in {Y, O, E}) are excluded.

    Returns a sorted list of (child_cui, parent_cui) tuples.
    """
    log.info("Scanning MRREL.RRF for IS_A edges (~1 min) ...")

    # Build child -> set of parents, restricted to KG CUIs
    child_to_parents: dict[str, set[str]] = defaultdict(set)
    total_lines    = 0
    skipped_sup    = 0
    pairs_found    = 0

    with open(mrrel_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            total_lines += 1
            if total_lines % 5_000_000 == 0:
                log.info("  ... %s lines read, %s IS_A pairs so far",
                         f"{total_lines:,}", f"{pairs_found:,}")

            parts = line.rstrip("\n").split("|")
            if len(parts) <= _MRREL_MINCOLS:
                continue

            # Skip suppressed entries
            sup = parts[_MRREL_SUPPRESS]
            if sup in {"Y", "O", "E"}:
                skipped_sup += 1
                continue

            cui1 = parts[_MRREL_CUI1]
            rel  = parts[_MRREL_REL]
            cui2 = parts[_MRREL_CUI2]

            # Only IS_A relations
            if rel not in ISA_RELTYPES:
                continue

            # Both endpoints must be in the KG
            if cui1 not in all_kg_cuis or cui2 not in all_kg_cuis:
                continue

            # No self-loops
            if cui1 == cui2:
                continue

            if cui2 not in child_to_parents[cui1]:
                child_to_parents[cui1].add(cui2)
                pairs_found += 1

    log.info(
        "  Scanned %s lines | %s suppressed skipped | %s IS_A pairs in KG",
        f"{total_lines:,}", f"{skipped_sup:,}", f"{pairs_found:,}",
    )

    # BFS upward from benchmark seed CUIs
    edges: set[tuple[str, str]] = set()
    frontier = set(seed_cuis)

    for hop in range(max_hops):
        next_frontier: set[str] = set()
        for child in frontier:
            for parent in child_to_parents.get(child, set()):
                if (child, parent) not in edges:
                    edges.add((child, parent))
                    next_frontier.add(parent)
        log.info("  Hop %d: +%d edges, %d new ancestor nodes",
                 hop + 1, len(edges), len(next_frontier))
        if not next_frontier:
            break
        frontier = next_frontier

    return sorted(edges)


# ── Writer ─────────────────────────────────────────────────────────────────────

def write_isa_csv(edges: list[tuple[str, str]], out_path: str, cui_names: dict):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["child_cui", "child_name", "parent_cui", "parent_name"])
        for child, parent in edges:
            w.writerow([
                child, cui_names.get(child, ""),
                parent, cui_names.get(parent, ""),
            ])
    log.info("  ✓ %s  (%d IS_A edges)", out_path, len(edges))


# ── Coverage report ────────────────────────────────────────────────────────────

def print_coverage_report(
    seed_cuis: set[str],
    edges: list[tuple[str, str]],
    cui_names: dict[str, str],
):
    child_cuis  = {c for c, _ in edges}
    parent_cuis = {p for _, p in edges}
    covered     = seed_cuis & child_cuis
    uncovered   = seed_cuis - child_cuis

    print()
    print("┌─────────────────────────────────────────────────────┐")
    print("│  IS_A HIERARCHY COVERAGE                            │")
    print("├─────────────────────────────────────────────────────┤")
    print(f"│  Benchmark diagnoses              : {len(seed_cuis):>5}           │")
    print(f"│  Diagnoses WITH IS_A parent       : {len(covered):>5}"
          f"  ({100*len(covered)/len(seed_cuis):.0f}%)       │")
    print(f"│  Diagnoses WITHOUT IS_A parent    : {len(uncovered):>5}           │")
    print(f"│  Ancestor nodes added             : {len(parent_cuis):>5}           │")
    print(f"│  Total IS_A edges                 : {len(edges):>5}           │")
    print("└─────────────────────────────────────────────────────┘")

    if uncovered:
        print("\n  Diagnoses with no IS_A parent (leaf-only nodes):")
        for cui in sorted(uncovered):
            print(f"    {cui}  {cui_names.get(cui, '')}")

    # Sample hierarchy chains
    child_to_parents_list: dict[str, list[str]] = defaultdict(list)
    for c, p in edges:
        child_to_parents_list[c].append(p)

    print("\n  Sample IS_A chains (up to 5):")
    shown = 0
    for cui in sorted(seed_cuis):
        if cui not in child_to_parents_list:
            continue
        parents = child_to_parents_list[cui]
        chain = (
            f"{cui_names.get(cui, cui)} "
            f"→ {' | '.join(cui_names.get(p, p) for p in parents[:3])}"
        )
        print(f"    {chain}")
        shown += 1
        if shown >= 5:
            break


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Step 4: Extract IS_A hierarchy edges from UMLS MRREL "
            "for the benchmark diagnosis CUIs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/build_dx_hierarchy.py \\
      --mrrel        sources/umls/MRREL.RRF \\
      --dx_alignment output/dx_alignment.csv \\
      --nodes_csv    output/nodes_strict.csv \\
      --out_dir      output \\
      --max_hops     2
        """,
    )
    ap.add_argument("--mrrel",        required=True, metavar="PATH",
                    help="UMLS MRREL.RRF file")
    ap.add_argument("--dx_alignment", required=True, metavar="PATH",
                    help="dx_alignment.csv from align_dataset_to_umls.py")
    ap.add_argument("--nodes_csv",    required=True, metavar="PATH",
                    help="nodes_strict.csv from umls_extractor.py")
    ap.add_argument("--out_dir",      default="output", metavar="DIR",
                    help="Output directory (default: output)")
    ap.add_argument("--max_hops",     type=int, default=2, metavar="N",
                    help=(
                        "Ancestor levels to traverse upward (default: 2). "
                        "2 hops gives family + superfamily grouping without "
                        "collapsing to trivial UMLS supersenses."
                    ))
    args = ap.parse_args()

    for path in [args.mrrel, args.dx_alignment, args.nodes_csv]:
        if not os.path.exists(path):
            ap.error(f"File not found: {path}")

    os.makedirs(args.out_dir, exist_ok=True)

    log.info("═" * 55)
    log.info("DxSxKG IS_A Hierarchy Extractor")
    log.info("  MRREL      : %s", args.mrrel)
    log.info("  max_hops   : %d", args.max_hops)
    log.info("═" * 55)

    log.info("\n[1/3] Loading CUI sets ...")
    seed_cuis   = load_dx_cuis(args.dx_alignment)
    all_kg_cuis = load_all_kg_cuis(args.nodes_csv)
    cui_names   = load_cui_names(args.nodes_csv)

    log.info("\n[2/3] Extracting IS_A edges ...")
    edges = extract_isa_edges(
        mrrel_path  = args.mrrel,
        seed_cuis   = seed_cuis,
        all_kg_cuis = all_kg_cuis,
        max_hops    = args.max_hops,
    )

    log.info("\n[3/3] Writing output ...")
    out_csv = os.path.join(args.out_dir, "isa_edges.csv")
    write_isa_csv(edges, out_csv, cui_names)
    print_coverage_report(seed_cuis, edges, cui_names)

    print()
    log.info(
        "Done. Next step: python scripts/filter_isa_edges.py "
        "--isa_edges %s ...",
        out_csv,
    )


if __name__ == "__main__":
    main()
