#!/usr/bin/env python3
# =============================================================================
# umls_extractor.py
# =============================================================================
#
# Step 1 of the DxSxKG build pipeline.
# Extracts Diagnosis nodes, Symptom nodes, and HAS_SYMPTOM edges
# directly from UMLS RRF files.
#
# Output files (written to --out_dir)
# ─────────────────────────────────────────────────────────────────────────────
#   nodes_strict.csv       Diagnosis + Symptom nodes (used by all downstream)
#   edges_strict.csv       Raw HAS_SYMPTOM edges from UMLS
#   norm2cuis_strict.json  Normalized string → [list of CUIs]  (multi-valued)
#   stats_strict.json      Extraction statistics
#
#   (replace "strict" with "expanded" if --mode expanded is used)
#
# Pipeline position
# ─────────────────────────────────────────────────────────────────────────────
#   umls_extractor.py          →  nodes_strict.csv, edges_strict.csv
#   align_dataset_to_umls.py   →  dx_alignment.csv, sx_alignment.csv
#   build_dx_hierarchy.py      →  isa_edges.csv
#   filter_isa_edges.py        →  isa_edges_filtered.csv
#   build_dxsxkg.py            →  output/kg/ using edges_strict.csv
#   check_coverage.py          →  coverage_report.txt
#   import_to_neo4j.py         →  Neo4j graph
#
# Usage
# ─────────────────────────────────────────────────────────────────────────────
#   python scripts/umls_extractor.py \
#       --umls_dir sources/umls \
#       --out_dir  output \
#       --mode     strict
#
# UMLS files expected inside --umls_dir:
#   MRCONSO.RRF   (concept names and synonyms)
#   MRREL.RRF     (relationships between concepts)
#   MRSTY.RRF     (semantic type assignments)
#
# =============================================================================

import os
import csv
import json
import argparse
import logging
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Semantic types ─────────────────────────────────────────────────────────────
#
# Strict (default): well-defined disease, neoplasm, and symptom types
# Expanded: also adds laboratory or test results as symptom candidates
#
# T047  Disease or Syndrome
# T048  Mental or Behavioral Dysfunction
# T184  Sign or Symptom
# T033  Finding  ← needed for Edema, Rales, Dyspnea, Weight Loss, Sweating etc.

DISEASE_STYS_STRICT   = {"T047", "T048", "T191"}
DISEASE_STYS_EXPANDED = DISEASE_STYS_STRICT

SYMPTOM_STYS_STRICT   = {"T184", "T033"}
SYMPTOM_STYS_EXPANDED = SYMPTOM_STYS_STRICT | {"T034"}   # Lab or Test Result


# ── Relation types ─────────────────────────────────────────────────────────────
#
# Only RELA values (fine-grained) are matched here.
# REL fallback is handled in load_relations() for empty-RELA rows.
#
# Direction note: both "disease→symptom" and "symptom→disease" directions
# appear in MRREL. load_relations() normalises both to disease→symptom.

STRICT_RELS = {
    "has_manifestation",           # disease → symptom  (direct)
    "has_sign_or_symptom",         # disease → symptom
    "has_finding",                 # disease → finding
    "has_associated_finding",      # disease → associated finding
    "has_defining_characteristic", # disease → defining feature
    "manifestation_of",            # symptom → disease  (reversed in loader)
    "may_be_finding_of_disease",   # symptom → disease  (reversed in loader)
}

EXPANDED_RELS = STRICT_RELS | {
    "clinically_associated_with",
    "associated_with",
    "has_associated_condition",
    "co-occurs_with",
    "due_to",
    "has_related_factor",
}


# ── Source vocabulary priority ─────────────────────────────────────────────────
#
# Lower index = higher priority for preferred name selection.
# SNOMEDCT_US is the gold standard for clinical terminology.

PREFERRED_SOURCES = [
    "SNOMEDCT_US", "ICD10CM", "ICD10", "MSH", "NCI",
    "HPO", "OMIM", "MEDCIN", "MTH",
]
PREFERRED_TTYS = {"PT", "PN", "PF", "MH", "HT", "FN"}


# ── MRCONSO column indices (0-based) ───────────────────────────────────────────
# CUI|LAT|TS|LUI|STT|SUI|ISPREF|AUI|SAUI|SCUI|SDUI|SAB|TTY|CODE|STR|SRL|SUPPRESS|CVF
#  0    1   2   3   4   5    6    7    8    9   10   11  12   13  14  15    16     17

_MRCONSO_CUI  = 0
_MRCONSO_LAT  = 1
_MRCONSO_SAB  = 11
_MRCONSO_TTY  = 12
_MRCONSO_CODE = 13
_MRCONSO_STR  = 14
_MRCONSO_SUP  = 16
_MRCONSO_MINCOLS = 17

# ── MRREL column indices (0-based) ─────────────────────────────────────────────
# CUI1|AUI1|STYPE1|REL|CUI2|AUI2|STYPE2|RELA|RUI|SRUI|SAB|SL|RG|DIR|SUPPRESS|CVF
#  0    1     2     3    4    5     6     7    8    9   10  11  12  13    14    15

_MRREL_CUI1 = 0
_MRREL_REL  = 3
_MRREL_CUI2 = 4
_MRREL_RELA = 7
_MRREL_SAB  = 10
_MRREL_SUP  = 14
_MRREL_MINCOLS = 15

# ── MRSTY column indices (0-based) ─────────────────────────────────────────────
# CUI|TUI|STN|STY|ATUI|CVF
#  0   1   2   3   4    5

_MRSTY_CUI = 0
_MRSTY_TUI = 1


# ── Normalisation ──────────────────────────────────────────────────────────────

def normalise(s: str) -> str:
    """
    Lowercase + collapse whitespace + strip parenthetical qualifiers.
    'Dyspnea (finding)' → 'dyspnea'

    MUST be kept identical across:
      umls_extractor.py  ←  here
      align_dataset_to_umls.py
      check_coverage.py
    """
    if not s:
        return ""
    s = s.strip()
    if s.endswith(")") and "(" in s:
        base = s[:s.rfind("(")].strip()
        if base:
            s = base
    return " ".join(s.lower().split())


def expand_slash_compound(term: str) -> list[str]:
    """
    'Runny/Stuffy Nose'  →  ['Runny Nose', 'Stuffy Nose']
    'Nausea/Vomiting'    →  ['Nausea', 'Vomiting']
    Returns [] if the pattern is not recognised.
    """
    if "/" not in term:
        return []
    parts = term.split("/")
    if len(parts) != 2:
        return []
    left, right = parts[0].strip(), parts[1].strip()
    right_words = right.split()
    if len(right_words) >= 2:
        # 'Runny/Stuffy Nose' → left='Runny', right='Stuffy Nose'
        # shared tail = 'Nose'  → ['Runny Nose', 'Stuffy Nose']
        shared = " ".join(right_words[1:])
        return [f"{left} {shared}", right]
    # 'Nausea/Vomiting' → ['Nausea', 'Vomiting']
    return [left, right]


def get_source_rank(sab: str) -> int:
    """Lower rank = more preferred source vocabulary."""
    try:
        return PREFERRED_SOURCES.index(sab)
    except ValueError:
        return 99


# ── UMLS file readers ──────────────────────────────────────────────────────────

def load_semantic_types(mrsty_path: str) -> dict[str, set[str]]:
    """Returns {cui: set_of_TUIs}."""
    log.info("Loading MRSTY.RRF ...")
    cui2stys: dict[str, set] = defaultdict(set)
    with open(mrsty_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("|")
            if len(p) > _MRSTY_TUI:
                cui2stys[p[_MRSTY_CUI]].add(p[_MRSTY_TUI])
    log.info("  %s concepts with semantic types", f"{len(cui2stys):,}")
    return dict(cui2stys)


def load_concept_names(
    mrconso_path: str,
    cui2stys: dict,
    disease_stys: set,
    symptom_stys: set,
) -> tuple[dict, dict, dict, set]:
    """
    Parse MRCONSO.RRF and build node dicts + normalised lookup index.

    Returns
    -------
    disease_nodes : dict  cui → {name, synonyms, icd10, pref_source, all_sources}
    symptom_nodes : dict  cui → {name, synonyms, pref_source, all_sources}
    norm2cuis     : dict  normalised_string → [list of CUIs]  (multi-valued)
    overlap_cuis  : set   CUIs with both disease AND symptom semantic types
    """
    log.info("Loading MRCONSO.RRF (may take 1–2 min) ...")

    # cui → [(src_rank, tty_pref, sab, tty, string)]
    cui_entries: dict[str, list] = defaultdict(list)
    cui_icd10:   dict[str, str]  = {}
    cui_sources: dict[str, set]  = defaultdict(set)

    with open(mrconso_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("|")
            if len(p) < _MRCONSO_MINCOLS:
                continue

            cui  = p[_MRCONSO_CUI]
            lat  = p[_MRCONSO_LAT]
            sab  = p[_MRCONSO_SAB]
            tty  = p[_MRCONSO_TTY]
            code = p[_MRCONSO_CODE]
            name = p[_MRCONSO_STR]
            sup  = p[_MRCONSO_SUP]

            # English only; skip suppressed entries
            if lat != "ENG" or sup in {"Y", "O", "E"}:
                continue

            # Only process CUIs with relevant semantic types
            stys = cui2stys.get(cui, set())
            if not (stys & disease_stys or stys & symptom_stys):
                continue

            src_rank = get_source_rank(sab)
            tty_pref = 0 if tty in PREFERRED_TTYS else 1
            cui_entries[cui].append((src_rank, tty_pref, sab, tty, name))
            cui_sources[cui].add(sab)

            # Record first ICD-10 code seen for this CUI
            if sab in {"ICD10CM", "ICD10"} and cui not in cui_icd10:
                cui_icd10[cui] = code

    log.info("  %s relevant CUIs found", f"{len(cui_entries):,}")

    disease_nodes: dict[str, dict] = {}
    symptom_nodes: dict[str, dict] = {}
    norm2cuis: dict[str, list]     = defaultdict(list)

    for cui, entries in cui_entries.items():
        stys       = cui2stys.get(cui, set())
        is_disease = bool(stys & disease_stys)
        is_symptom = bool(stys & symptom_stys)

        # Best name = lowest src_rank, then preferred TTY, then alphabetical
        entries.sort(key=lambda x: (x[0], x[1], x[4]))
        best_name = entries[0][4]
        best_sab  = entries[0][2]

        # All unique names as synonym candidates
        all_names = list({e[4] for e in entries})
        synonyms  = [n for n in all_names if n != best_name]

        # Expand slash compounds (e.g. Runny/Stuffy Nose)
        for n in list(all_names):
            synonyms.extend(expand_slash_compound(n))
        synonyms = list(set(synonyms))

        sources_str = "|".join(sorted(cui_sources[cui]))

        entry = {
            "name":        best_name,
            "synonyms":    synonyms,
            "icd10":       cui_icd10.get(cui, ""),
            "pref_source": best_sab,
            "all_sources": sources_str,
        }

        # Build normalised lookup (multi-valued — never collapse multiple CUIs)
        for text in [best_name] + synonyms:
            key = normalise(text)
            if key and cui not in norm2cuis[key]:
                norm2cuis[key].append(cui)

        # CUIs with both types go to disease_nodes only (avoids dual labels)
        if is_disease:
            disease_nodes[cui] = entry
        elif is_symptom:
            symptom_nodes[cui] = entry

    # Detect overlap CUIs for stats/logging
    overlap_cuis = set(disease_nodes) & set(symptom_nodes)

    log.info("  %s disease nodes", f"{len(disease_nodes):,}")
    log.info("  %s symptom nodes", f"{len(symptom_nodes):,}")
    log.info("  %s CUIs in both groups (disease wins)", f"{len(overlap_cuis):,}")
    log.info("  %s normalised strings indexed", f"{len(norm2cuis):,}")

    return disease_nodes, symptom_nodes, dict(norm2cuis), overlap_cuis


def load_relations(
    mrrel_path: str,
    disease_cuis: set,
    symptom_cuis: set,
    allowed_rels: set,
) -> list[dict]:
    """
    Extract HAS_SYMPTOM edges from MRREL.RRF.

    Direction handling
    ──────────────────
    UMLS stores relationships in both directions. We normalise everything
    to (disease → symptom):

      Forward : CUI1 ∈ disease, CUI2 ∈ symptom  →  store as (CUI1, CUI2)
      Reversed: CUI1 ∈ symptom, CUI2 ∈ disease  →  store as (CUI2, CUI1)

    RELA vs REL
    ───────────
    RELA (fine-grained) is used when present.
    REL (coarse) is the fallback for rows where RELA is empty.

    Output columns
    ──────────────
    src_cui, dst_cui, type, umls_rel, umls_rel_attr,
    umls_source_vocab, umls_direction, has_umls_support
    (Column names match what build_hybrid_dxsxkg.py expects.)
    """
    mode_label = "strict" if allowed_rels <= STRICT_RELS else "expanded"
    log.info("Loading MRREL.RRF mode=%s ...", mode_label)

    edges: list[dict] = []
    seen:  set        = set()
    lines_read        = 0
    lines_skipped_sup = 0

    with open(mrrel_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            lines_read += 1
            if lines_read % 5_000_000 == 0:
                log.info(
                    "  ... %s lines read, %s edges so far",
                    f"{lines_read:,}", f"{len(edges):,}",
                )

            p = line.rstrip("\n").split("|")
            if len(p) < _MRREL_MINCOLS:
                continue

            cui1 = p[_MRREL_CUI1]
            rel  = p[_MRREL_REL].lower()    # coarse  e.g. ro, rn, par
            cui2 = p[_MRREL_CUI2]
            rela = p[_MRREL_RELA].lower()   # fine    e.g. has_manifestation
            sab  = p[_MRREL_SAB]
            sup  = p[_MRREL_SUP]

            if sup in {"Y", "O", "E"}:
                lines_skipped_sup += 1
                continue

            # Use RELA when present; fall back to REL
            effective_rel = rela if rela else rel

            if effective_rel not in allowed_rels:
                continue

            # ── Forward: disease → symptom ──────────────────────────────────
            if cui1 in disease_cuis and cui2 in symptom_cuis:
                key = (cui1, cui2)
                if key not in seen:
                    seen.add(key)
                    edges.append({
                        "src_cui":          cui1,
                        "dst_cui":          cui2,
                        "type":             "HAS_SYMPTOM",
                        "has_umls_support": "True",
                        "umls_rel":         rela or "",
                        "umls_rel_attr":    rel,
                        "umls_source_vocab": sab,
                        "umls_direction":   "forward",
                    })

            # ── Reversed: symptom → disease (normalise to disease → symptom) ─
            elif cui1 in symptom_cuis and cui2 in disease_cuis:
                key = (cui2, cui1)
                if key not in seen:
                    seen.add(key)
                    edges.append({
                        "src_cui":          cui2,
                        "dst_cui":          cui1,
                        "type":             "HAS_SYMPTOM",
                        "has_umls_support": "True",
                        "umls_rel":         rela or "",
                        "umls_rel_attr":    rel,
                        "umls_source_vocab": sab,
                        "umls_direction":   "reversed",
                    })

    log.info("  %s lines read", f"{lines_read:,}")
    log.info("  %s suppressed lines skipped", f"{lines_skipped_sup:,}")
    log.info("  %s HAS_SYMPTOM edges extracted", f"{len(edges):,}")
    return edges


# ── Statistics ─────────────────────────────────────────────────────────────────

def compute_stats(
    disease_nodes: dict,
    symptom_nodes: dict,
    edges: list,
    norm2cuis: dict,
    overlap_cuis: set,
    mode: str,
) -> dict:
    collision_keys = {k: v for k, v in norm2cuis.items() if len(v) > 1}
    top_collisions = sorted(collision_keys.items(), key=lambda x: -len(x[1]))[:10]

    edge_by_vocab: dict[str, int] = defaultdict(int)
    edge_by_rel:   dict[str, int] = defaultdict(int)
    for e in edges:
        edge_by_vocab[e["umls_source_vocab"]] += 1
        edge_by_rel[e["umls_rel"]]            += 1

    return {
        "mode":                   mode,
        "disease_nodes":          len(disease_nodes),
        "symptom_nodes":          len(symptom_nodes),
        "total_nodes":            len(disease_nodes) + len(symptom_nodes),
        "has_symptom_edges":      len(edges),
        "overlap_cuis":           len(overlap_cuis),
        "norm_strings_total":     len(norm2cuis),
        "norm_strings_multi_cui": len(collision_keys),
        "collision_rate_pct":     round(
            100 * len(collision_keys) / len(norm2cuis), 2) if norm2cuis else 0,
        "top_collision_examples": [{"key": k, "cuis": v} for k, v in top_collisions],
        "edges_by_vocab":         dict(edge_by_vocab),
        "edges_by_rel":           dict(edge_by_rel),
    }


def log_stats(stats: dict):
    log.info("─" * 55)
    log.info("EXTRACTION STATISTICS  mode=%s", stats["mode"])
    log.info("─" * 55)
    log.info("  Disease nodes     : %s", f"{stats['disease_nodes']:,}")
    log.info("  Symptom nodes     : %s", f"{stats['symptom_nodes']:,}")
    log.info("  Overlap CUIs      : %s", f"{stats['overlap_cuis']:,}")
    log.info("  HAS_SYMPTOM edges : %s", f"{stats['has_symptom_edges']:,}")
    log.info("  Norm strings      : %s", f"{stats['norm_strings_total']:,}")
    log.info("  Multi-CUI strings : %s (%.1f%%)",
             stats["norm_strings_multi_cui"], stats["collision_rate_pct"])
    log.info("  Edges by relation :")
    for rel, cnt in sorted(stats["edges_by_rel"].items(), key=lambda x: -x[1]):
        log.info("    %-40s %s", rel or "(empty)", f"{cnt:,}")


# ── Writers ────────────────────────────────────────────────────────────────────

def write_nodes_csv(path: str, disease_nodes: dict, symptom_nodes: dict):
    """
    Writes nodes_strict.csv (or nodes_expanded.csv).
    Column order matches what build_dxsxkg.py and align_dataset_to_umls.py expect.
    """
    fieldnames = ["cui", "label", "name", "synonyms",
                  "icd10", "pref_source", "all_sources"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cui, d in disease_nodes.items():
            w.writerow({
                "cui":         cui,
                "label":       "Diagnosis",
                "name":        d["name"],
                "synonyms":    "|".join(d["synonyms"]),
                "icd10":       d["icd10"],
                "pref_source": d["pref_source"],
                "all_sources": d["all_sources"],
            })
        for cui, d in symptom_nodes.items():
            w.writerow({
                "cui":         cui,
                "label":       "Symptom",
                "name":        d["name"],
                "synonyms":    "|".join(d["synonyms"]),
                "icd10":       "",
                "pref_source": d["pref_source"],
                "all_sources": d["all_sources"],
            })
    log.info(
        "  ✓ %s nodes → %s",
        f"{len(disease_nodes) + len(symptom_nodes):,}", path,
    )


def write_edges_csv(path: str, edges: list):
    """
    Writes edges_strict.csv (or edges_expanded.csv).
    Column names match what build_hybrid_dxsxkg.py expects as input.
    """
    fieldnames = [
        "src_cui", "dst_cui", "type",
        "has_umls_support",
        "umls_rel", "umls_rel_attr",
        "umls_source_vocab", "umls_direction",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(edges)
    log.info("  ✓ %s edges → %s", f"{len(edges):,}", path)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Step 1: Extract DxSxKG nodes and edges from UMLS RRF files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard (strict) extraction
  python scripts/umls_extractor.py \\
      --umls_dir sources/umls \\
      --out_dir  output \\
      --mode     strict

  # Expanded extraction (more edges, weaker clinical support)
  python scripts/umls_extractor.py \\
      --umls_dir sources/umls \\
      --out_dir  output \\
      --mode     expanded
        """,
    )
    ap.add_argument(
        "--umls_dir", required=True, metavar="DIR",
        help="Directory containing MRCONSO.RRF, MRREL.RRF, MRSTY.RRF",
    )
    ap.add_argument(
        "--out_dir", default="output", metavar="DIR",
        help="Output directory (default: output)",
    )
    ap.add_argument(
        "--mode", choices=["strict", "expanded"], default="strict",
        help=(
            "strict: use only direct disease-symptom relations (recommended). "
            "expanded: also include weaker associations."
        ),
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Verify UMLS files exist
    for fname in ["MRCONSO.RRF", "MRREL.RRF", "MRSTY.RRF"]:
        p = os.path.join(args.umls_dir, fname)
        if not os.path.exists(p):
            ap.error(f"UMLS file not found: {p}")

    # Select semantic types and relations based on mode
    if args.mode == "strict":
        disease_stys = DISEASE_STYS_STRICT
        symptom_stys = SYMPTOM_STYS_STRICT
        allowed_rels = STRICT_RELS
    else:
        disease_stys = DISEASE_STYS_EXPANDED
        symptom_stys = SYMPTOM_STYS_EXPANDED
        allowed_rels = EXPANDED_RELS

    log.info("═" * 55)
    log.info("DxSxKG UMLS Extractor   mode=%s", args.mode)
    log.info("  UMLS dir   : %s", args.umls_dir)
    log.info("  Output dir : %s", args.out_dir)
    log.info("  Disease STY: %s", sorted(disease_stys))
    log.info("  Symptom STY: %s", sorted(symptom_stys))
    log.info("  Relations  : %d allowed", len(allowed_rels))
    log.info("═" * 55)

    # ── Step 1: semantic types ─────────────────────────────────────────────────
    log.info("\n[1/4] Loading semantic types ...")
    cui2stys = load_semantic_types(os.path.join(args.umls_dir, "MRSTY.RRF"))

    # ── Step 2: concept names ──────────────────────────────────────────────────
    log.info("\n[2/4] Loading concept names ...")
    disease_nodes, symptom_nodes, norm2cuis, overlap_cuis = load_concept_names(
        os.path.join(args.umls_dir, "MRCONSO.RRF"),
        cui2stys, disease_stys, symptom_stys,
    )

    # ── Step 3: relations ──────────────────────────────────────────────────────
    log.info("\n[3/4] Loading relations ...")
    edges = load_relations(
        os.path.join(args.umls_dir, "MRREL.RRF"),
        set(disease_nodes.keys()),
        set(symptom_nodes.keys()),
        allowed_rels,
    )

    # ── Step 4: write output ───────────────────────────────────────────────────
    log.info("\n[4/4] Writing output files ...")

    nodes_path = os.path.join(args.out_dir, f"nodes_{args.mode}.csv")
    edges_path = os.path.join(args.out_dir, f"edges_{args.mode}.csv")
    norm_path  = os.path.join(args.out_dir, f"norm2cuis_{args.mode}.json")
    stats_path = os.path.join(args.out_dir, f"stats_{args.mode}.json")

    write_nodes_csv(nodes_path, disease_nodes, symptom_nodes)
    write_edges_csv(edges_path, edges)

    with open(norm_path, "w", encoding="utf-8") as f:
        json.dump(norm2cuis, f)
    log.info("  ✓ norm2cuis → %s", norm_path)

    stats = compute_stats(
        disease_nodes, symptom_nodes, edges, norm2cuis, overlap_cuis, args.mode
    )
    log_stats(stats)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    log.info("  ✓ stats → %s", stats_path)

    print()
    print("┌─────────────────────────────────────────────────────┐")
    print("│  UMLS EXTRACTION COMPLETE                           │")
    print("├─────────────────────────────────────────────────────┤")
    print(f"│  Mode                       : {args.mode:<23}│")
    print(f"│  Disease (DxNode) extracted : {len(disease_nodes):>10,}          │")
    print(f"│  Symptom (SxNode) extracted : {len(symptom_nodes):>10,}          │")
    print(f"│  HAS_SYMPTOM edges          : {len(edges):>10,}          │")
    print("├─────────────────────────────────────────────────────┤")
    print(f"│  nodes_{args.mode}.csv → next: align_dataset_to_umls.py  │")
    print("└─────────────────────────────────────────────────────┘")


if __name__ == "__main__":
    main()
