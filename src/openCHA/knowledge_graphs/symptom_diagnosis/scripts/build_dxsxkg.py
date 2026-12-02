#!/usr/bin/env python3
# =============================================================================
# build_dxsxkg.py
# =============================================================================
#
# Assembles the complete DxSxKG from processed UMLS source files and
# benchmark terminology-alignment tables, preserves source provenance, and
# writes a validated, self-contained KG manifest that the import script
# can load directly into Neo4j.
#
# Output
# ──────
# output/
#   kg_nodes.csv        All DxNode and SxNode records
#   kg_has_symptom.csv  UMLS-derived HAS_SYMPTOM edges
#   kg_isa.csv          All IS_A edges (hierarchy)
#   kg_manifest.json    Statistics and provenance summary
#
# Usage
# ─────
# python scripts/build_dxsxkg.py \
#     --nodes_csv    output/nodes_strict.csv \
#     --edges_csv    output/edges_strict.csv \
#     --isa_csv      output/isa_edges_filtered.csv \
#     --dx_align     output/dx_alignment.csv \
#     --sx_align     output/sx_alignment.csv \
#     --out_dir      output/kg
#
# =============================================================================

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Loaders ────────────────────────────────────────────────────────────────────

def load_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_alignment(path: str) -> dict[str, dict]:
    """dataset_term → row (matched only)."""
    rows = load_csv(path)
    return {r["dataset_term"]: r for r in rows if r["matched"] == "True"}


def as_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# ── Writers ────────────────────────────────────────────────────────────────────

def write_csv(path: str, rows: list[dict], fieldnames: list[str] | None = None):
    if not rows:
        log.warning("No rows to write: %s", path)
        return
    fields = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log.info("  ✓ Written %s rows → %s", f"{len(rows):,}", path)


# ── Build pipeline ─────────────────────────────────────────────────────────────

def build_nodes(
    nodes_raw: list[dict],
    dx_align: dict[str, dict],
    sx_align: dict[str, dict],
) -> tuple[list[dict], list[dict], dict[str, int]]:
    """
    Split UMLS nodes into diagnosis and symptom roles, then project aligned CUIs
    into the dataset role when UMLS assigns only the opposite semantic type.

    A projection reuses the same CUI and terminology; it does not create a new
    medical concept or a diagnosis-symptom edge.
    """
    dx_nodes, sx_nodes = [], []
    source_by_cui: dict[str, dict] = {}
    for row in nodes_raw:
        source_by_cui[row["cui"]] = row
        if row["label"] == "Diagnosis":
            dx_nodes.append(row)
        else:
            sx_nodes.append(row)

    dx_cuis = {row["cui"] for row in dx_nodes}
    sx_cuis = {row["cui"] for row in sx_nodes}
    projected_dx = 0
    projected_sx = 0

    for alignment in dx_align.values():
        cui = alignment["cui"]
        if cui not in dx_cuis and cui in source_by_cui:
            projected = dict(source_by_cui[cui])
            projected["label"] = "Diagnosis"
            dx_nodes.append(projected)
            dx_cuis.add(cui)
            projected_dx += 1

    for alignment in sx_align.values():
        cui = alignment["cui"]
        if cui not in sx_cuis and cui in source_by_cui:
            projected = dict(source_by_cui[cui])
            projected["label"] = "Symptom"
            sx_nodes.append(projected)
            sx_cuis.add(cui)
            projected_sx += 1

    log.info(
        "Nodes assembled: %s DxNode, %s SxNode",
        f"{len(dx_nodes):,}", f"{len(sx_nodes):,}",
    )
    log.info(
        "  Dataset-role projections: %d Diagnosis, %d Symptom",
        projected_dx,
        projected_sx,
    )
    return dx_nodes, sx_nodes, {
        "Diagnosis": projected_dx,
        "Symptom": projected_sx,
    }


def build_edges(
    edges_raw: list[dict],
) -> list[dict]:
    """Copy the extracted UMLS edges without injecting benchmark pairs."""
    result = [dict(row) for row in edges_raw]
    log.info(
        "Edges before deduplication: %s total (%s UMLS-supported, "
        "%s dataset-supported, %s correction-tagged)",
        f"{len(result):,}",
        f"{sum(1 for r in result if r['has_umls_support'] == 'True'):,}",
        f"{sum(1 for r in result if r['has_dataset_support'] == 'True'):,}",
        f"{sum(1 for r in result if r.get('correction')):,}",
    )
    return result


def build_isa(isa_raw: list[dict]) -> list[dict]:
    log.info("IS_A edges: %s", f"{len(isa_raw):,}")
    return isa_raw


def deduplicate_edges(edges: list[dict]) -> list[dict]:
    """
    Remove duplicate (src_cui, dst_cui) pairs.
    Preserve the union of provenance flags and correction tags. For numeric
    support counts, keep the maximum value rather than double-counting the
    same edge.
    """
    seen: dict[tuple, dict] = {}
    for row in edges:
        key = (row["src_cui"], row["dst_cui"])
        if key not in seen:
            seen[key] = dict(row)
            continue

        existing = seen[key]
        row_has_umls = row.get("has_umls_support") == "True"
        existing_has_umls = existing.get("has_umls_support") == "True"
        merged = dict(row if row_has_umls and not existing_has_umls else existing)

        for flag in ("has_umls_support", "has_dataset_support"):
            merged[flag] = (
                "True"
                if existing.get(flag) == "True" or row.get(flag) == "True"
                else "False"
            )

        for field in ("train_support", "val_support", "total_support"):
            merged[field] = str(
                max(as_int(existing.get(field, 0)), as_int(row.get(field, 0)))
            )

        for field in (
            "umls_rel",
            "umls_rel_attr",
            "umls_source_vocab",
            "umls_direction",
        ):
            if not merged.get(field):
                merged[field] = existing.get(field) or row.get(field) or ""

        correction_tags = {
            tag
            for value in (existing.get("correction", ""), row.get("correction", ""))
            for tag in value.split("|")
            if tag
        }
        merged["correction"] = "|".join(sorted(correction_tags))
        seen[key] = merged
    result = list(seen.values())
    n_dupes = len(edges) - len(result)
    if n_dupes:
        log.info("  Removed %d duplicate edges", n_dupes)
    log.info(
        "Final edge provenance: %s UMLS-supported, %s dataset-supported, "
        "%s correction-tagged",
        f"{sum(1 for r in result if r.get('has_umls_support') == 'True'):,}",
        f"{sum(1 for r in result if r.get('has_dataset_support') == 'True'):,}",
        f"{sum(1 for r in result if r.get('correction')):,}",
    )
    return result


def validate(
    dx_nodes: list[dict],
    sx_nodes: list[dict],
    edges: list[dict],
    isa: list[dict],
    dx_align: dict[str, dict],
    sx_align: dict[str, dict],
) -> bool:
    """
    Validate referential integrity and mapped-CUI availability.

    Dataset coverage is intentionally handled by check_coverage.py so this
    assembly step does not add or require held-out diagnosis-symptom pairs.
    """
    dx_cuis = {r["cui"] for r in dx_nodes}
    sx_cuis = {r["cui"] for r in sx_nodes}
    all_cuis = dx_cuis | sx_cuis

    missing_edge_sources = {
        row["src_cui"] for row in edges if row["src_cui"] not in dx_cuis
    }
    missing_edge_targets = {
        row["dst_cui"] for row in edges if row["dst_cui"] not in sx_cuis
    }
    missing_isa_children = {
        row["child_cui"] for row in isa if row["child_cui"] not in all_cuis
    }
    missing_isa_parents = {
        row["parent_cui"] for row in isa if row["parent_cui"] not in all_cuis
    }
    missing_dx_alignments = {
        row["cui"] for row in dx_align.values() if row["cui"] not in dx_cuis
    }
    missing_sx_alignments = {
        row["cui"] for row in sx_align.values() if row["cui"] not in sx_cuis
    }

    checks = {
        "HAS_SYMPTOM source CUIs": missing_edge_sources,
        "HAS_SYMPTOM target CUIs": missing_edge_targets,
        "IS_A child CUIs": missing_isa_children,
        "IS_A parent CUIs": missing_isa_parents,
        "diagnosis alignment CUIs": missing_dx_alignments,
        "symptom alignment CUIs": missing_sx_alignments,
    }
    log.info("Validation:")
    ok = True
    for label, missing in checks.items():
        if missing:
            ok = False
            sample = ", ".join(sorted(missing)[:5])
            log.error("  ✗ %s: %d missing (%s)", label, len(missing), sample)
        else:
            log.info("  ✓ %s", label)

    return ok


def write_manifest(
    out_dir: str,
    dx_nodes: list[dict],
    sx_nodes: list[dict],
    edges: list[dict],
    isa: list[dict],
    role_projections: dict[str, int],
):
    manifest = {
        "description": (
            "DxSxKG — Diagnosis-Symptom Knowledge Graph for "
            "ambiguity-aware clinical AI."
        ),
        "schema": {
            "nodes": [
                {"file": "kg_nodes.csv",
                 "labels": ["DxNode", "SxNode"],
                 "key": "cui",
                 "columns": "cui, label, name, synonyms, icd10, pref_source, all_sources"},
            ],
            "relationships": [
                {"file": "kg_has_symptom.csv",
                 "type": "HAS_SYMPTOM",
                 "from": "DxNode.cui → src_cui",
                 "to":   "SxNode.cui → dst_cui"},
                {"file": "kg_isa.csv",
                 "type": "IS_A",
                 "from": "DxNode.cui → child_cui",
                 "to":   "DxNode.cui → parent_cui"},
            ],
        },
        "statistics": {
            "DxNode":                     len(dx_nodes),
            "SxNode":                     len(sx_nodes),
            "HAS_SYMPTOM_total":          len(edges),
            "HAS_SYMPTOM_umls":           sum(1 for e in edges if e.get("has_umls_support") == "True"),
            "HAS_SYMPTOM_dataset":        sum(1 for e in edges if e.get("has_dataset_support") == "True"),
            "HAS_SYMPTOM_correction_tagged": sum(
                1 for e in edges if e.get("correction", "")
            ),
            "IS_A":                       len(isa),
            "role_projected_diagnoses":   role_projections["Diagnosis"],
            "role_projected_symptoms":    role_projections["Symptom"],
        },
        "role_projection": (
            "Aligned CUIs may be represented in both Diagnosis and Symptom "
            "roles when the benchmark role differs from the UMLS semantic type."
        ),
        "sources": {
            "UMLS":    "UMLS Metathesaurus — MRCONSO, MRSTY, MRREL",
            "dataset": (
                "Synthea terminology alignment only; benchmark relations are "
                "not included"
            ),
            "IS_A":    "UMLS MRREL PAR/RB relations, semantically filtered",
        },
    }
    path = os.path.join(out_dir, "kg_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log.info("  ✓ Manifest → %s", path)
    return manifest


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Build DxSxKG: assemble UMLS-derived nodes, edges, and hierarchy "
            "using frozen benchmark terminology alignments."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard build
  python scripts/build_dxsxkg.py \\
      --nodes_csv output/nodes_strict.csv \\
      --edges_csv output/edges_strict.csv \\
      --isa_csv   output/isa_edges_filtered.csv \\
      --dx_align  output/dx_alignment.csv \\
      --sx_align  output/sx_alignment.csv \\
      --out_dir   output/kg

  # Validate only (no output files)
  python scripts/build_dxsxkg.py ... --validate_only
        """,
    )
    ap.add_argument("--nodes_csv",    required=True, metavar="PATH",
                    help="nodes_strict.csv (DxNode + SxNode records)")
    ap.add_argument("--edges_csv",    required=True, metavar="PATH",
                    help="edges_strict.csv (UMLS-derived HAS_SYMPTOM edges)")
    ap.add_argument("--isa_csv",      required=True, metavar="PATH",
                    help="isa_edges_filtered.csv (IS_A hierarchy)")
    ap.add_argument("--dx_align",     required=True, metavar="PATH",
                    help="dx_alignment.csv")
    ap.add_argument("--sx_align",     required=True, metavar="PATH",
                    help="sx_alignment.csv")
    ap.add_argument("--out_dir",      default="output/kg", metavar="DIR",
                    help="Output directory for KG CSV files (default: output/kg)")
    ap.add_argument("--validate_only",action="store_true",
                    help="Run validation checks only, do not write output files")
    args = ap.parse_args()

    # Validate inputs exist
    for path in [args.nodes_csv, args.edges_csv, args.isa_csv,
                 args.dx_align, args.sx_align]:
        if not os.path.exists(path):
            log.error("File not found: %s", path)
            sys.exit(1)

    log.info("Loading source files ...")
    nodes_raw = load_csv(args.nodes_csv)
    edges_raw = load_csv(args.edges_csv)
    isa_raw   = load_csv(args.isa_csv)
    dx_align  = load_alignment(args.dx_align)
    sx_align  = load_alignment(args.sx_align)

    log.info("Building KG ...")
    dx_nodes, sx_nodes, role_projections = build_nodes(
        nodes_raw, dx_align, sx_align
    )

    edges = build_edges(edges_raw)
    edges = deduplicate_edges(edges)
    isa   = build_isa(isa_raw)

    log.info("Validating KG completeness ...")
    ok = validate(dx_nodes, sx_nodes, edges, isa, dx_align, sx_align)
    if not ok:
        log.error("Validation failed — check the errors above")
        sys.exit(1)
    log.info("  Validation passed ✓")

    if args.validate_only:
        log.info("Validate-only mode — no files written.")
        return

    # Write output
    os.makedirs(args.out_dir, exist_ok=True)
    log.info("Writing KG files to %s ...", args.out_dir)

    # Merge dx + sx into one nodes file (label column distinguishes them)
    all_nodes = dx_nodes + sx_nodes
    node_fields = ["cui", "label", "name", "synonyms", "icd10",
                   "pref_source", "all_sources"]
    write_csv(os.path.join(args.out_dir, "kg_nodes.csv"), all_nodes, node_fields)

    edge_fields = ["src_cui", "dst_cui", "type",
                   "has_umls_support", "umls_rel", "umls_rel_attr",
                   "umls_source_vocab", "umls_direction",
                   "has_dataset_support", "train_support", "val_support",
                   "total_support", "correction"]
    write_csv(os.path.join(args.out_dir, "kg_has_symptom.csv"), edges, edge_fields)

    isa_fields = ["child_cui", "child_name", "parent_cui", "parent_name"]
    write_csv(os.path.join(args.out_dir, "kg_isa.csv"), isa, isa_fields)

    manifest = write_manifest(
        args.out_dir, dx_nodes, sx_nodes, edges, isa, role_projections
    )

    # Print summary
    stats = manifest["statistics"]
    print()
    print("┌─────────────────────────────────────────────────────┐")
    print("│  DxSxKG BUILD COMPLETE                              │")
    print("├─────────────────────────────────────────────────────┤")
    print(f"│  DxNodes (Diagnosis)        : {stats['DxNode']:>10,}          │")
    print(f"│  SxNodes (Symptom)          : {stats['SxNode']:>10,}          │")
    print(f"│  HAS_SYMPTOM edges (total)  : {stats['HAS_SYMPTOM_total']:>10,}          │")
    print(f"│    UMLS-supported           : {stats['HAS_SYMPTOM_umls']:>10,}          │")
    print(f"│    Dataset-supported        : {stats['HAS_SYMPTOM_dataset']:>10,}          │")
    print(f"│    Correction-tagged        : {stats['HAS_SYMPTOM_correction_tagged']:>10,}          │")
    print(f"│  IS_A edges                 : {stats['IS_A']:>10,}          │")
    print(f"│  Role projections (Dx/Sx)  : {stats['role_projected_diagnoses']:>4,}/{stats['role_projected_symptoms']:<4,}          │")
    print("├─────────────────────────────────────────────────────┤")
    print(f"│  Output: {args.out_dir:<43}│")
    print("└─────────────────────────────────────────────────────┘")


if __name__ == "__main__":
    main()
