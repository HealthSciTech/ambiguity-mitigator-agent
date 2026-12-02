#!/usr/bin/env python3
# =============================================================================
# import_to_neo4j.py
# =============================================================================
#
# Imports the built DxSxKG (from build_dxsxkg.py) into Neo4j.
#
# What is created
# ───────────────
#   Constraints & indexes  Uniqueness on DxNode.cui, SxNode.cui
#   (:DxNode)              Diagnosis nodes
#   (:SxNode)              Symptom nodes
#   (:DxNode)-[:HAS_SYMPTOM]->(:SxNode)
#   (:DxNode)-[:IS_A]->(:DxNode)        IS_A ancestor nodes created if absent
#
# Idempotent: uses MERGE throughout — safe to re-run after partial failures.
#
# Usage
# ─────
# export NEO4J_PASSWORD='your-password'
# python scripts/import_to_neo4j.py \
#     --kg_dir   output/kg \
#     --uri      bolt://localhost:7687 \
#     --user     neo4j \
#     --database neo4j
#
# Optional flags:
#   --clear     Delete all existing nodes and relationships first
#   --dry-run   Validate KG files only, do not write to Neo4j
#   --batch     UNWIND batch size (default: 2000)
#
# =============================================================================

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BATCH_DEFAULT = 2_000


# ── File loading ───────────────────────────────────────────────────────────────

def load_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_manifest(kg_dir: str) -> dict:
    path = os.path.join(kg_dir, "kg_manifest.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def validate_kg_dir(kg_dir: str) -> bool:
    required = {
        "kg_nodes.csv": {"cui", "label", "name"},
        "kg_has_symptom.csv": {"src_cui", "dst_cui", "type"},
        "kg_isa.csv": {"child_cui", "parent_cui"},
    }
    ok = True
    for fname, expected_columns in required.items():
        path = os.path.join(kg_dir, fname)
        if not os.path.exists(path):
            log.error("Missing KG file: %s", path)
            ok = False
            continue
        with open(path, newline="", encoding="utf-8") as f:
            fieldnames = set(csv.DictReader(f).fieldnames or [])
        missing_columns = expected_columns - fieldnames
        if missing_columns:
            log.error(
                "Invalid %s: missing columns %s",
                path,
                ", ".join(sorted(missing_columns)),
            )
            ok = False
            continue
        log.info("  ✓ %s", fname)

    manifest_path = os.path.join(kg_dir, "kg_manifest.json")
    if os.path.exists(manifest_path):
        try:
            load_manifest(kg_dir)
            log.info("  ✓ kg_manifest.json")
        except (OSError, json.JSONDecodeError) as exc:
            log.error("Invalid manifest %s: %s", manifest_path, exc)
            ok = False
    return ok


# ── Neo4j connection ───────────────────────────────────────────────────────────

class Neo4jImporter:
    """
    Manages all Neo4j write operations for DxSxKG import.
    Uses UNWIND-batched Cypher for performance.
    """

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        database: str,
        batch_size: int,
    ):
        try:
            from neo4j import GraphDatabase
        except ImportError:
            log.error(
                "neo4j driver not installed. Run:  pip install neo4j"
            )
            sys.exit(1)
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._driver.verify_connectivity()
        self._database = database
        self._batch  = batch_size
        log.info("Connected to Neo4j at %s (database=%s)", uri, database)

    def close(self):
        self._driver.close()

    def _run(self, query: str, **params):
        with self._driver.session(database=self._database) as s:
            return s.run(query, **params)

    def _run_batched(self, query: str, rows: list[dict]):
        with self._driver.session(database=self._database) as s:
            for i in range(0, len(rows), self._batch):
                s.run(query, rows=rows[i : i + self._batch])

    # ── Setup ──────────────────────────────────────────────────────────────────

    def clear(self):
        log.warning(
            "Clearing ALL nodes and relationships — this cannot be undone."
        )
        with self._driver.session(database=self._database) as s:
            # Delete in batches to avoid memory errors on large graphs
            while True:
                result = s.run(
                    "MATCH (n) WITH n LIMIT 50000 DETACH DELETE n "
                    "RETURN count(n) AS deleted"
                )
                deleted = result.single()["deleted"]
                log.info("  Deleted %s nodes ...", f"{deleted:,}")
                if deleted == 0:
                    break
        log.info("Graph cleared.")

    def create_schema(self):
        """Unique constraints + covering indexes for fast MERGE."""
        with self._driver.session(database=self._database) as s:
            # Constraints (also create an index)
            for label, prop in [("DxNode", "cui"), ("SxNode", "cui")]:
                try:
                    s.run(
                        f"CREATE CONSTRAINT IF NOT EXISTS "
                        f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
                    )
                except Exception as e:
                    log.debug("Constraint note: %s", e)

            # Additional index on name for text lookup
            for label in ("DxNode", "SxNode"):
                try:
                    s.run(
                        f"CREATE INDEX IF NOT EXISTS "
                        f"FOR (n:{label}) ON (n.name)"
                    )
                except Exception:
                    pass

        log.info("Schema: constraints and indexes created.")

    # ── Node import ────────────────────────────────────────────────────────────

    def import_nodes(self, nodes: list[dict]):
        """
        Upsert all DxNode and SxNode records.
        Splits by label, then batches with UNWIND.
        """
        dx = [r for r in nodes if r.get("label") == "Diagnosis"]
        sx = [r for r in nodes if r.get("label") == "Symptom"]

        log.info("Importing %s DxNodes ...", f"{len(dx):,}")
        t0 = time.perf_counter()
        self._import_node_label(dx, "DxNode")
        log.info("  Done in %.1fs", time.perf_counter() - t0)

        log.info("Importing %s SxNodes ...", f"{len(sx):,}")
        t0 = time.perf_counter()
        self._import_node_label(sx, "SxNode")
        log.info("  Done in %.1fs", time.perf_counter() - t0)

    def _import_node_label(self, nodes: list[dict], label: str):
        rows = [
            {
                "cui":        r.get("cui", ""),
                "name":       r.get("name", ""),
                "synonyms":   r.get("synonyms", ""),
                "icd10":      r.get("icd10", ""),
                "pref_source": r.get("pref_source", ""),
                "all_sources": r.get("all_sources", ""),
            }
            for r in nodes
        ]
        query = f"""
        UNWIND $rows AS row
        MERGE (n:{label} {{cui: row.cui}})
        SET n.name        = row.name,
            n.synonyms    = row.synonyms,
            n.icd10       = row.icd10,
            n.pref_source = row.pref_source,
            n.all_sources = row.all_sources
        """
        total, written = len(rows), 0
        with self._driver.session(database=self._database) as s:
            for i in range(0, total, self._batch):
                s.run(query, rows=rows[i : i + self._batch])
                written += min(self._batch, total - i)
                if written % 100_000 == 0 or written == total:
                    log.info("  %s / %s %s nodes", f"{written:,}", f"{total:,}", label)

    # ── HAS_SYMPTOM import ─────────────────────────────────────────────────────

    def import_has_symptom(self, edges: list[dict]):
        log.info("Importing %s HAS_SYMPTOM edges ...", f"{len(edges):,}")
        t0 = time.perf_counter()

        rows = [
            {
                "src":          e["src_cui"],
                "dst":          e["dst_cui"],
                "has_umls":     e.get("has_umls_support", "False") == "True",
                "umls_rel":     e.get("umls_rel", ""),
                "umls_vocab":   e.get("umls_source_vocab", ""),
                "has_dataset":  e.get("has_dataset_support", "False") == "True",
                "train_sup":    _int(e.get("train_support", 0)),
                "val_sup":      _int(e.get("val_support", 0)),
                "total_sup":    _int(e.get("total_support", 0)),
                "correction":   e.get("correction", ""),
            }
            for e in edges
        ]
        query = """
        UNWIND $rows AS row
        MATCH (dx:DxNode {cui: row.src})
        MATCH (sx:SxNode {cui: row.dst})
        MERGE (dx)-[r:HAS_SYMPTOM]->(sx)
        SET r.has_umls_support    = row.has_umls,
            r.umls_rel            = row.umls_rel,
            r.umls_source_vocab   = row.umls_vocab,
            r.has_dataset_support = row.has_dataset,
            r.train_support       = row.train_sup,
            r.val_support         = row.val_sup,
            r.total_support       = row.total_sup,
            r.correction          = row.correction
        """
        total, written = len(rows), 0
        with self._driver.session(database=self._database) as s:
            for i in range(0, total, self._batch):
                s.run(query, rows=rows[i : i + self._batch])
                written += min(self._batch, total - i)
                if written % 20_000 == 0 or written == total:
                    log.info(
                        "  %s / %s edges (%.1fs)",
                        f"{written:,}", f"{total:,}",
                        time.perf_counter() - t0,
                    )

        log.info("  Done in %.1fs", time.perf_counter() - t0)

    # ── IS_A import ────────────────────────────────────────────────────────────

    def import_isa(self, isa_edges: list[dict]):
        log.info("Importing %s IS_A edges ...", f"{len(isa_edges):,}")
        t0 = time.perf_counter()

        # Ensure all ancestor (parent) DxNodes exist before creating edges
        parent_rows = [
            {"cui": e["parent_cui"], "name": e.get("parent_name", e["parent_cui"])}
            for e in isa_edges
        ]
        with self._driver.session(database=self._database) as s:
            for i in range(0, len(parent_rows), self._batch):
                s.run(
                    """
                    UNWIND $rows AS row
                    MERGE (n:DxNode {cui: row.cui})
                    ON CREATE SET n.name           = row.name,
                                  n.hierarchy_only = true
                    """,
                    rows=parent_rows[i : i + self._batch],
                )

        # Create IS_A relationships
        edge_rows = [
            {"child": e["child_cui"], "parent": e["parent_cui"]}
            for e in isa_edges
        ]
        with self._driver.session(database=self._database) as s:
            for i in range(0, len(edge_rows), self._batch):
                s.run(
                    """
                    UNWIND $rows AS row
                    MATCH (child:DxNode  {cui: row.child})
                    MATCH (parent:DxNode {cui: row.parent})
                    MERGE (child)-[:IS_A]->(parent)
                    """,
                    rows=edge_rows[i : i + self._batch],
                )

        log.info("  Done in %.1fs", time.perf_counter() - t0)

    # ── Stats ──────────────────────────────────────────────────────────────────

    def print_stats(self):
        """Query and print final KG statistics."""
        with self._driver.session(database=self._database) as s:
            dx   = s.run("MATCH (n:DxNode) RETURN count(n) AS c").single()["c"]
            sx   = s.run("MATCH (n:SxNode) RETURN count(n) AS c").single()["c"]
            hs   = s.run("MATCH ()-[:HAS_SYMPTOM]->() RETURN count(*) AS c").single()["c"]
            isa  = s.run("MATCH ()-[:IS_A]->() RETURN count(*) AS c").single()["c"]
            umls = s.run(
                "MATCH ()-[r:HAS_SYMPTOM]->() WHERE r.has_umls_support = true "
                "RETURN count(r) AS c"
            ).single()["c"]
            data = s.run(
                "MATCH ()-[r:HAS_SYMPTOM]->() WHERE r.has_dataset_support = true "
                "RETURN count(r) AS c"
            ).single()["c"]
            corr = s.run(
                "MATCH ()-[r:HAS_SYMPTOM]->() WHERE r.correction <> '' "
                "RETURN count(r) AS c"
            ).single()["c"]

        print()
        print("┌─────────────────────────────────────────────────────────┐")
        print("│  NEO4J IMPORT COMPLETE  —  DxSxKG                      │")
        print("├─────────────────────────────────────────────────────────┤")
        print(f"│  DxNodes (Diagnosis)        : {dx:>10,}              │")
        print(f"│  SxNodes (Symptom)          : {sx:>10,}              │")
        print(f"│  HAS_SYMPTOM edges (total)  : {hs:>10,}              │")
        print(f"│    UMLS-supported           : {umls:>10,}              │")
        print(f"│    Dataset-supported        : {data:>10,}              │")
        print(f"│    Manual corrections       : {corr:>10,}              │")
        print(f"│  IS_A edges                 : {isa:>10,}              │")
        print("└─────────────────────────────────────────────────────────┘")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Import the built DxSxKG into Neo4j. "
            "Run build_dxsxkg.py first to produce the KG CSV files."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard import
  export NEO4J_PASSWORD='your-password'
  python scripts/import_to_neo4j.py \\
      --kg_dir   output/kg \\
      --uri      bolt://localhost:7687 \\
      --user     neo4j \\
      --database neo4j

  # Rebuild from scratch
  python scripts/import_to_neo4j.py ... --clear

  # Validate files only (no Neo4j connection needed)
  python scripts/import_to_neo4j.py --kg_dir output/kg --dry-run
        """,
    )
    ap.add_argument("--kg_dir",   required=True, metavar="DIR",
                    help="Directory containing KG CSV files (from build_dxsxkg.py)")
    ap.add_argument(
        "--uri",
        default=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        help="Neo4j bolt URI (default: NEO4J_URI or bolt://localhost:7687)",
    )
    ap.add_argument(
        "--user",
        default=os.environ.get("NEO4J_USER", "neo4j"),
        help="Neo4j username (default: NEO4J_USER or neo4j)",
    )
    ap.add_argument(
        "--password",
        default=os.environ.get("NEO4J_PASSWORD", ""),
        help="Neo4j password (prefer the NEO4J_PASSWORD environment variable)",
    )
    ap.add_argument(
        "--database",
        default=os.environ.get("NEO4J_DATABASE", "neo4j"),
        help="Neo4j database (default: NEO4J_DATABASE or neo4j)",
    )
    ap.add_argument("--clear",    action="store_true",
                    help="Delete all existing data before import (irreversible)")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true",
                    help="Validate KG files only — do not connect to Neo4j")
    ap.add_argument("--batch",    type=int, default=BATCH_DEFAULT, metavar="N",
                    help=f"UNWIND batch size (default: {BATCH_DEFAULT})")
    args = ap.parse_args()

    # ── Validate KG files ──────────────────────────────────────────────────────
    log.info("Validating KG files in %s ...", args.kg_dir)
    if not validate_kg_dir(args.kg_dir):
        log.error(
            "KG files missing. Run build_dxsxkg.py first to generate them."
        )
        sys.exit(1)

    if args.dry_run:
        log.info("Dry-run: KG files are valid. No Neo4j writes performed.")
        return
    if not args.password:
        ap.error(
            "Neo4j password is required. Set NEO4J_PASSWORD or pass --password."
        )

    # ── Load KG files ──────────────────────────────────────────────────────────
    log.info("Loading KG files ...")
    t_total = time.perf_counter()

    nodes  = load_csv(os.path.join(args.kg_dir, "kg_nodes.csv"))
    edges  = load_csv(os.path.join(args.kg_dir, "kg_has_symptom.csv"))
    isa    = load_csv(os.path.join(args.kg_dir, "kg_isa.csv"))
    manifest = load_manifest(args.kg_dir)

    if manifest:
        stats = manifest.get("statistics", {})
        log.info(
            "  Manifest: %s DxNodes, %s SxNodes, %s HAS_SYMPTOM, %s IS_A",
            f"{stats.get('DxNode', '?'):,}" if isinstance(stats.get('DxNode'), int) else "?",
            f"{stats.get('SxNode', '?'):,}" if isinstance(stats.get('SxNode'), int) else "?",
            f"{stats.get('HAS_SYMPTOM_total', '?'):,}" if isinstance(stats.get('HAS_SYMPTOM_total'), int) else "?",
            f"{stats.get('IS_A', '?'):,}" if isinstance(stats.get('IS_A'), int) else "?",
        )

    # ── Connect and import ─────────────────────────────────────────────────────
    db = Neo4jImporter(
        args.uri, args.user, args.password, args.database, args.batch
    )

    if args.clear:
        if input("  Type 'yes' to confirm clearing the graph: ").strip() != "yes":
            log.info("Aborted.")
            db.close()
            return
        db.clear()

    db.create_schema()
    db.import_nodes(nodes)
    db.import_has_symptom(edges)
    db.import_isa(isa)
    db.print_stats()

    elapsed = time.perf_counter() - t_total
    log.info("Total import time: %.1f seconds", elapsed)
    db.close()


if __name__ == "__main__":
    main()
