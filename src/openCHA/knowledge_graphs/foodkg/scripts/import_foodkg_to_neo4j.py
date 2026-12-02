#!/usr/bin/env python3
"""Import generated FoodSafetyKG CSV files into Neo4j.

The builder writes files below ``out/nodes`` and ``out/edges``. Neo4j
``file:///`` URLs resolve inside the server's configured import directory, so
stage those two generated directories there before running this script.

Curated import:

    cp -R out/nodes out/edges "$NEO4J_IMPORT_DIR/"
    python scripts/import_foodkg_to_neo4j.py --clear

If the directories are staged below a subdirectory such as
``$NEO4J_IMPORT_DIR/foodkg``, add ``--csv-prefix foodkg``.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import PurePosixPath
from typing import Dict

from neo4j import GraphDatabase


DEFAULT_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
DEFAULT_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
DEFAULT_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


def csv_urls(prefix: str) -> Dict[str, str]:
    """Return validated Neo4j file URLs for all supported generated files."""
    prefix = prefix.strip("/")
    if prefix and (
        not re.fullmatch(r"[A-Za-z0-9._/-]+", prefix)
        or ".." in PurePosixPath(prefix).parts
    ):
        raise ValueError(
            "--csv-prefix may contain only letters, numbers, '.', '_', '/', "
            "and '-' and may not contain '..'"
        )

    def url(group: str, filename: str) -> str:
        path = PurePosixPath(prefix) / group / filename if prefix else (
            PurePosixPath(group) / filename
        )
        return f"file:///{path.as_posix()}"

    return {
        # Curated nodes
        "condition_nodes": url("nodes", "nodes_condition.csv"),
        "condition_alias_nodes": url("nodes", "nodes_condition_alias.csv"),
        "food_property_nodes": url("nodes", "nodes_food_property.csv"),
        "ingredient_nodes": url("nodes", "nodes_ingredient.csv"),
        "food_phrase_nodes": url("nodes", "nodes_food_phrase.csv"),
        # Curated edges
        "condition_alias_edges": url("edges", "edges_condition_alias_of.csv"),
        "condition_isa_edges": url("edges", "edges_condition_isa.csv"),
        "food_ingredient_edges": url("edges", "edges_food_has_ingredient.csv"),
        "ingredient_property_edges": url(
            "edges", "edges_ingredient_has_property.csv"
        ),
        "property_risk_edges": url(
            "edges", "edges_property_risky_for_condition.csv"
        ),
        "property_safe_edges": url(
            "edges", "edges_property_safe_for_condition.csv"
        ),
        "food_risk_shortcuts": url(
            "edges", "edges_food_risky_for_condition_shortcut.csv"
        ),
        "food_safe_shortcuts": url(
            "edges", "edges_food_safe_for_condition_shortcut.csv"
        ),
        # Optional UMLS
        "umls_nodes": url("nodes", "nodes_umls_concept.csv"),
        "umls_same_as_edges": url(
            "edges", "edges_condition_same_as_umls.csv"
        ),
        "umls_isa_edges": url("edges", "edges_condition_isa_umls.csv"),
        # Optional USDA
        "food_item_nodes": url("nodes", "nodes_food_item.csv"),
        "nutrient_nodes": url("nodes", "nodes_nutrient.csv"),
        "food_item_property_edges": url(
            "edges", "edges_food_item_has_property.csv"
        ),
        "food_nutrient_edges": url(
            "edges", "edges_food_has_nutrient.csv"
        ),
        "food_item_ingredient_edges": url(
            "edges", "edges_food_item_has_ingredient.csv"
        ),
        "food_item_risk_edges": url(
            "edges", "edges_food_item_risky_for_condition.csv"
        ),
    }


def run(driver, database: str, cypher: str, label: str = "") -> None:
    if label:
        print(f"  → {label}...")
    with driver.session(database=database) as session:
        session.run(cypher).consume()


def count(driver, database: str, cypher: str, label: str) -> None:
    with driver.session(database=database) as session:
        record = session.run(cypher).single()
        print(f"  ✓ {label}: {record[0]:,}")


def clear_database(driver, database: str) -> None:
    print("\n[1/7] Clearing the selected Neo4j database...")
    run(driver, database, "MATCH (n) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS")


def create_constraints(driver, database: str, include_umls: bool, include_usda: bool) -> None:
    print("\n[2/7] Creating uniqueness constraints...")
    labels = [
        "Condition",
        "ConditionFamily",
        "ConditionAlias",
        "FoodPhrase",
        "Ingredient",
        "FoodProperty",
    ]
    if include_umls:
        labels.append("UMLSConcept")
    if include_usda:
        labels.extend(["FoodItem", "Nutrient"])

    for label in labels:
        constraint_name = f"{label.lower()}_id_unique"
        run(
            driver,
            database,
            f"CREATE CONSTRAINT {constraint_name} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.id IS UNIQUE",
            f"{label}.id",
        )


def load_condition_nodes(
    driver, database: str, urls: Dict[str, str], include_umls: bool
) -> None:
    print("\n[3/7] Loading condition nodes...")
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["condition_nodes"]}' AS row
        WITH row WHERE row.label = 'Condition'
        MERGE (n:Condition {{id: row.id}})
        SET n.name = row.name, n.source = row.source
        """,
        "Condition nodes",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["condition_nodes"]}' AS row
        WITH row WHERE row.label = 'ConditionFamily'
        MERGE (n:ConditionFamily {{id: row.id}})
        SET n.name = row.name, n.source = row.source
        """,
        "ConditionFamily nodes",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["condition_alias_nodes"]}' AS row
        MERGE (n:ConditionAlias {{id: row.id}})
        SET n.text = row.text
        """,
        "ConditionAlias nodes",
    )
    if include_umls:
        run(
            driver,
            database,
            f"""
            LOAD CSV WITH HEADERS FROM '{urls["umls_nodes"]}' AS row
            MERGE (n:UMLSConcept {{id: row.id}})
            SET n.cui = row.cui, n.name = row.name, n.source = row.source
            """,
            "UMLSConcept nodes",
        )


def load_food_nodes(
    driver, database: str, urls: Dict[str, str]
) -> None:
    print("\n[4/7] Loading curated food nodes...")
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_property_nodes"]}' AS row
        MERGE (n:FoodProperty {{id: row.id}})
        SET n.name = row.name,
            n.description = row.description,
            n.threshold = row.threshold,
            n.unit = row.unit,
            n.source_name = row.source_name,
            n.source_url = row.source_url,
            n.evidence_level = row.evidence_level
        """,
        "FoodProperty nodes",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["ingredient_nodes"]}' AS row
        MERGE (n:Ingredient {{id: row.id}})
        SET n.name = row.name
        """,
        "Ingredient nodes",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_phrase_nodes"]}' AS row
        MERGE (n:FoodPhrase {{id: row.id}})
        SET n.name = row.name
        """,
        "FoodPhrase nodes",
    )


def load_curated_edges(
    driver,
    database: str,
    urls: Dict[str, str],
    include_umls: bool,
) -> None:
    print("\n[5/7] Loading curated relationships...")
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["condition_alias_edges"]}' AS row
        MATCH (a:ConditionAlias {{id: row.start_id}})
        MATCH (b:Condition {{id: row.end_id}})
        MERGE (a)-[r:ALIAS_OF]->(b)
        SET r.source = row.source
        """,
        "ALIAS_OF",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["condition_isa_edges"]}' AS row
        MATCH (a {{id: row.start_id}})
        MATCH (b:ConditionFamily {{id: row.end_id}})
        MERGE (a)-[r:IS_A]->(b)
        SET r.source = row.source
        """,
        "curated IS_A",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_ingredient_edges"]}' AS row
        MATCH (a:FoodPhrase {{id: row.start_id}})
        MATCH (b:Ingredient {{id: row.end_id}})
        MERGE (a)-[r:HAS_INGREDIENT]->(b)
        SET r.source = row.source
        """,
        "FoodPhrase HAS_INGREDIENT",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["ingredient_property_edges"]}' AS row
        MATCH (a:Ingredient {{id: row.start_id}})
        MATCH (b:FoodProperty {{id: row.end_id}})
        MERGE (a)-[r:HAS_PROPERTY]->(b)
        SET r.source = row.source, r.evidence_level = row.evidence_level
        """,
        "Ingredient HAS_PROPERTY",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["property_risk_edges"]}' AS row
        MATCH (a:FoodProperty {{id: row.start_id}})
        MATCH (b:Condition {{id: row.end_id}})
        MERGE (a)-[r:RISKY_FOR]->(b)
        SET r.strength = row.strength,
            r.source_name = row.source_name,
            r.source_url = row.source_url,
            r.evidence_level = row.evidence_level
        """,
        "FoodProperty RISKY_FOR",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["property_safe_edges"]}' AS row
        MATCH (a:FoodProperty {{id: row.start_id}})
        MATCH (b:Condition {{id: row.end_id}})
        MERGE (a)-[r:SAFE_FOR]->(b)
        SET r.strength = row.strength,
            r.source_name = row.source_name,
            r.source_url = row.source_url,
            r.evidence_level = row.evidence_level
        """,
        "FoodProperty SAFE_FOR",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_risk_shortcuts"]}' AS row
        CALL {{
            WITH row
            MATCH (a:FoodPhrase {{id: row.start_id}})
            MATCH (b:Condition {{id: row.end_id}})
            MERGE (a)-[r:RISKY_FOR {{via_prop: row.via_prop}}]->(b)
            SET r.strength = row.strength,
                r.source_name = row.source_name,
                r.evidence_level = row.evidence_level,
                r.path = row.path
        }} IN TRANSACTIONS OF 500 ROWS
        """,
        "FoodPhrase RISKY_FOR shortcuts",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_safe_shortcuts"]}' AS row
        CALL {{
            WITH row
            MATCH (a:FoodPhrase {{id: row.start_id}})
            MATCH (b:Condition {{id: row.end_id}})
            MERGE (a)-[r:SAFE_FOR {{via_prop: row.via_prop}}]->(b)
            SET r.strength = row.strength,
                r.source_name = row.source_name,
                r.evidence_level = row.evidence_level,
                r.path = row.path
        }} IN TRANSACTIONS OF 500 ROWS
        """,
        "FoodPhrase SAFE_FOR shortcuts",
    )

    if include_umls:
        run(
            driver,
            database,
            f"""
            LOAD CSV WITH HEADERS FROM '{urls["umls_same_as_edges"]}' AS row
            MATCH (a:UMLSConcept {{id: row.start_id}})
            MATCH (b:Condition {{id: row.end_id}})
            MERGE (a)-[r:SAME_AS]->(b)
            SET r.source = row.source
            """,
            "UMLS SAME_AS",
        )
        run(
            driver,
            database,
            f"""
            LOAD CSV WITH HEADERS FROM '{urls["umls_isa_edges"]}' AS row
            MATCH (a:UMLSConcept {{id: row.start_id}})
            MATCH (b:UMLSConcept {{id: row.end_id}})
            MERGE (a)-[r:IS_A]->(b)
            SET r.source = row.source
            """,
            "UMLS IS_A",
        )


def load_usda(driver, database: str, urls: Dict[str, str]) -> None:
    print("\n[6/7] Loading optional USDA nodes and relationships...")
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_item_nodes"]}' AS row
        CALL {{
            WITH row
            MERGE (n:FoodItem {{id: row.id}})
            SET n.fdc_id = toInteger(row.fdc_id),
                n.name = row.name,
                n.data_type = row.data_type
        }} IN TRANSACTIONS OF 2000 ROWS
        """,
        "FoodItem nodes",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["nutrient_nodes"]}' AS row
        MERGE (n:Nutrient {{id: row.id}})
        SET n.nutrient_id = toInteger(row.nutrient_id),
            n.name = row.name,
            n.unit = row.unit
        """,
        "Nutrient nodes",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_item_property_edges"]}' AS row
        CALL {{
            WITH row
            MATCH (a:FoodItem {{id: row.start_id}})
            MATCH (b:FoodProperty {{id: row.end_id}})
            MERGE (a)-[r:HAS_PROPERTY]->(b)
            SET r.source = row.source
        }} IN TRANSACTIONS OF 2000 ROWS
        """,
        "FoodItem HAS_PROPERTY",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_nutrient_edges"]}' AS row
        CALL {{
            WITH row
            MATCH (a:FoodItem {{id: row.start_id}})
            MATCH (b:Nutrient {{id: row.end_id}})
            MERGE (a)-[r:HAS_NUTRIENT]->(b)
            SET r.amount = toFloat(row.amount), r.source = row.source
        }} IN TRANSACTIONS OF 2000 ROWS
        """,
        "FoodItem HAS_NUTRIENT",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_item_ingredient_edges"]}' AS row
        CALL {{
            WITH row
            MATCH (a:FoodItem {{id: row.start_id}})
            MATCH (b:Ingredient {{id: row.end_id}})
            MERGE (a)-[r:HAS_INGREDIENT]->(b)
            SET r.source = row.source
        }} IN TRANSACTIONS OF 2000 ROWS
        """,
        "FoodItem HAS_INGREDIENT",
    )
    run(
        driver,
        database,
        f"""
        LOAD CSV WITH HEADERS FROM '{urls["food_item_risk_edges"]}' AS row
        CALL {{
            WITH row
            MATCH (a:FoodItem {{id: row.start_id}})
            MATCH (b:Condition {{id: row.end_id}})
            MERGE (a)-[r:RISKY_FOR {{via_prop: row.via_prop}}]->(b)
            SET r.strength = row.strength,
                r.source_name = row.source_name,
                r.evidence_level = row.evidence_level,
                r.path = row.path
        }} IN TRANSACTIONS OF 2000 ROWS
        """,
        "FoodItem RISKY_FOR shortcuts",
    )


def verify(
    driver,
    database: str,
    include_umls: bool,
    include_usda: bool,
) -> None:
    print("\n[7/7] Verifying imported graph...")
    count(driver, database, "MATCH (n:FoodPhrase) RETURN count(n)", "FoodPhrase nodes")
    count(driver, database, "MATCH (n:Ingredient) RETURN count(n)", "Ingredient nodes")
    count(driver, database, "MATCH (n:FoodProperty) RETURN count(n)", "FoodProperty nodes")
    count(driver, database, "MATCH (n:Condition) RETURN count(n)", "Condition nodes")
    count(
        driver,
        database,
        "MATCH (n:ConditionFamily) RETURN count(n)",
        "ConditionFamily nodes",
    )
    count(
        driver,
        database,
        "MATCH ()-[:HAS_INGREDIENT]->() RETURN count(*)",
        "HAS_INGREDIENT relationships",
    )
    count(
        driver,
        database,
        "MATCH ()-[:HAS_PROPERTY]->() RETURN count(*)",
        "HAS_PROPERTY relationships",
    )
    count(
        driver,
        database,
        "MATCH ()-[:RISKY_FOR]->() RETURN count(*)",
        "RISKY_FOR relationships",
    )
    count(
        driver,
        database,
        "MATCH ()-[:SAFE_FOR]->() RETURN count(*)",
        "SAFE_FOR relationships",
    )
    count(driver, database, "MATCH ()-[:IS_A]->() RETURN count(*)", "IS_A relationships")
    if include_umls:
        count(
            driver,
            database,
            "MATCH (n:UMLSConcept) RETURN count(n)",
            "UMLSConcept nodes",
        )
    if include_usda:
        count(driver, database, "MATCH (n:FoodItem) RETURN count(n)", "FoodItem nodes")
        count(driver, database, "MATCH (n:Nutrient) RETURN count(n)", "Nutrient nodes")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import generated FoodSafetyKG CSV files into Neo4j."
    )
    parser.add_argument("--uri", default=DEFAULT_URI)
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--password", default=DEFAULT_PASSWORD)
    parser.add_argument("--database", default=DEFAULT_DATABASE)
    parser.add_argument(
        "--csv-prefix",
        default=os.getenv("NEO4J_CSV_PREFIX", ""),
        help=(
            "Subdirectory below the Neo4j import directory containing "
            "nodes/ and edges/ (default: import-directory root)"
        ),
    )
    parser.add_argument(
        "--include-umls",
        action="store_true",
        help="Import optional UMLS files generated by the builder",
    )
    parser.add_argument(
        "--include-usda",
        action="store_true",
        help="Import optional USDA files generated by the builder",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete all nodes and relationships in the selected database first",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing graph; do not import CSV files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate options and print Neo4j file URLs without requiring "
            "credentials or connecting to Neo4j."
        ),
    )
    args = parser.parse_args()

    urls = csv_urls(args.csv_prefix)
    print("FoodSafetyKG Neo4j import")
    print(f"  URI: {args.uri}")
    print(f"  Database: {args.database}")
    print(f"  CSV prefix: {args.csv_prefix or '(import-directory root)'}")
    print(f"  UMLS: {'included' if args.include_umls else 'not included'}")
    print(f"  USDA: {'included' if args.include_usda else 'not included'}")
    if args.dry_run:
        print("  Planned Neo4j CSV URLs:")
        for name, url in sorted(urls.items()):
            if (
                not args.include_umls and name.startswith("umls_")
            ) or (
                not args.include_usda
                and name in {
                    "food_item_nodes",
                    "nutrient_nodes",
                    "food_item_property_edges",
                    "food_nutrient_edges",
                    "food_item_ingredient_edges",
                    "food_item_risk_edges",
                }
            ):
                continue
            print(f"    {name}: {url}")
        print("Dry run complete: no Neo4j connection was made.")
        return

    if not args.password:
        parser.error("Set NEO4J_PASSWORD or provide --password")

    driver = GraphDatabase.driver(
        args.uri,
        auth=(args.user, args.password),
    )
    try:
        driver.verify_connectivity()
        print("  ✓ Connected")

        if args.verify_only:
            verify(driver, args.database, args.include_umls, args.include_usda)
            return

        if args.clear:
            clear_database(driver, args.database)
        create_constraints(
            driver,
            args.database,
            args.include_umls,
            args.include_usda,
        )
        load_condition_nodes(
            driver,
            args.database,
            urls,
            args.include_umls,
        )
        load_food_nodes(driver, args.database, urls)
        load_curated_edges(
            driver,
            args.database,
            urls,
            args.include_umls,
        )
        if args.include_usda:
            load_usda(driver, args.database, urls)
        verify(driver, args.database, args.include_umls, args.include_usda)
        print("\nFoodSafetyKG import complete.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
