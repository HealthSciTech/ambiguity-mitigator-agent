"""
check_neo4j_labels.py
======================
Lists every node label actually in your Neo4j database -- run this to see
what your diagnostic KG's nodes are really called (vs. what the code
assumes: "Symptom" and "Diagnosis").

Run from src/:
  export NEO4J_URI="bolt://127.0.0.1:7687"
  export NEO4J_PASSWORD="..."
  PYTHONPATH=. python check_neo4j_labels.py
"""

import os
from neo4j import GraphDatabase

def main() -> None:
    uri = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    if not password:
        raise RuntimeError("NEO4J_PASSWORD not set")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session(database=database) as session:
            print(f"Connected to: {uri} (database={database})\n")

            print("=== All node labels in this database ===")
            result = session.run("CALL db.labels()")
            labels = [r["label"] for r in result]
            for label in labels:
                print(f"  {label}")
            if not labels:
                print("  (none found -- database may be empty)")

            print("\n=== Node count per label ===")
            for label in labels:
                row = session.run(
                    f"MATCH (n:`{label}`) RETURN count(n) AS c"
                ).single()
                print(f"  {label}: {row['c']}")

            print("\n=== Sample node from each label ===")
            for label in labels[:10]:
                row = session.run(
                    f"MATCH (n:`{label}`) RETURN n LIMIT 1"
                ).single()
                if row:
                    props = dict(row["n"])
                    sample = {key: props[key] for key in list(props)[:4]}
                    print(f"  {label}: {sample}")

            print("\n=== Relationship count per type ===")
            result = session.run("CALL db.relationshipTypes()")
            for rel_type in [r["relationshipType"] for r in result]:
                row = session.run(
                    f"MATCH ()-[r:`{rel_type}`]->() RETURN count(r) AS c"
                ).single()
                print(f"  {rel_type}: {row['c']}")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
