# FoodSafetyKG

FoodSafetyKG is a research knowledge graph used by the ambiguity-mitigation
food-safety task. It represents relationships among food phrases,
ingredients, nutritional or biochemical properties, and health conditions.

This repository contains the graph-construction and Neo4j-import code, along
with manually authored rules. Large or license-controlled source datasets are
not distributed.

## Research-use disclaimer

FoodSafetyKG is intended for research and reproducibility only. It is not a
medical device, clinical guideline, or substitute for advice from a qualified
healthcare professional or registered dietitian. The rules simplify
condition-specific food considerations and may not account for portion size,
preparation, medications, disease severity, allergies, or individual patient
needs.

## Graph schema

The primary benchmark query path is:

```text
FoodPhrase
  └── HAS_INGREDIENT → Ingredient
        └── HAS_PROPERTY → FoodProperty
              ├── RISKY_FOR → Condition
              └── SAFE_FOR  → Condition
```

The graph also includes:

```text
ConditionAlias ── ALIAS_OF → Condition
Condition      ── IS_A     → ConditionFamily
FoodPhrase     ── RISKY_FOR / SAFE_FOR → Condition
```

The reported evaluation used the complete FoodSafetyKG, including USDA
FoodData Central food and nutrient records, UMLS 2025AA condition concepts,
and the curated guideline-rule layer. The Agent primarily traverses the
food-phrase, ingredient, property, and condition paths, but the complete graph
was loaded and available throughout evaluation.

## Directory layout

```text
foodkg/
├── README.md
├── scripts/
│   ├── build_foodkg_general.py
│   └── import_foodkg_to_neo4j.py
├── sources/
│   ├── rules/
│   │   ├── README.md
│   │   └── authored rule files
│   ├── umls/
│   │   └── README.md
│   └── usda/
│       └── README.md
└── out/
    └── README.md
```

## Requirements

- Python 3.11 or a compatible Python 3 version
- `pandas`
- Neo4j Python driver
- A running Neo4j instance for graph import and experiments

Install the direct Python dependencies with:

```bash
python -m pip install pandas neo4j
```

The complete project may require additional dependencies documented in the
repository-level `requirements.txt` or `pyproject.toml`.

## Build the reported full graph

The reported build requires the USDA FoodData Central full CSV release dated
18 December 2025 and licensed UMLS 2025AA source files. Place the source files
under `sources/usda/` and `sources/umls/` as documented in their READMEs, then
run:

Run from this `foodkg` directory:

```bash
python scripts/build_foodkg_general.py \
  --root .
```

The generated node and edge files are written to:

```text
out/nodes/
out/edges/
out/kg_stats.txt
```

Generated files should not be edited manually.

The reported full graph contains:

| Component | Count |
|---|---:|
| USDA food-item nodes | 2,085,340 |
| Nutrient nodes | 477 |
| Food-phrase nodes | 298 |
| Ingredient nodes | 130 |
| Food-property nodes | 60 |
| Condition nodes | 67 |
| Condition-family nodes | 16 |
| Condition-alias nodes | 138 |
| HAS_NUTRIENT relations | 27,094,028 |
| Derived food-item HAS_PROPERTY relations | 2,542,284 |
| Materialized food-item risk relations | 21,030,444 |
| Curated food-phrase-ingredient relations | 398 |
| Curated ingredient-property relations | 341 |
| Property-condition RISKY_FOR relations | 126 |
| Property-condition SAFE_FOR relations | 67 |

A different count indicates a different source release, rule registry, or
build configuration and must be recorded as a new graph build.

## Small smoke-test build

For development and CI only, the builder can construct the authored rule layer
without the licensed and large external sources:

```bash
python scripts/build_foodkg_general.py --root . --no-usda --no-umls
```

This smoke-test graph contains 714 nodes and 5,016 relations. It is useful for
testing rule integrity, but it is not the FoodSafetyKG artifact described in
the manuscript and must not be presented as the reported evaluation graph.

## Import into Neo4j

The importer uses Neo4j `file:///` URLs. These URLs resolve relative to the
Neo4j server's configured import directory, not relative to this repository.

Before importing, stage the generated directories in the Neo4j import
directory:

```bash
cp -R out/nodes out/edges "$NEO4J_IMPORT_DIR/"
```

Set connection credentials through environment variables:

```bash
export NEO4J_URI="neo4j://127.0.0.1:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="your-password"
```

For the reported full graph, run:

```bash
python scripts/import_foodkg_to_neo4j.py --clear
```

`--clear` deletes all existing data in the selected Neo4j database. Use it
only with a dedicated project database. Alternatively, create a new empty
database and omit `--clear`.

If `nodes` and `edges` are staged inside a subdirectory of Neo4j's import
directory, provide that relative location:

```bash
python scripts/import_foodkg_to_neo4j.py \
  --csv-prefix foodkg \
  --clear
```

Include the generated UMLS and USDA files when importing the reported graph:

```bash
python scripts/import_foodkg_to_neo4j.py --include-umls --include-usda
```

## Reproducibility information

For every reported experiment, record:

- repository commit
- Python version
- Neo4j version
- build command
- UMLS release (2025AA for the reported graph)
- USDA release (FoodData Central CSV 2025-12-18 for the reported graph)
- hashes of local source files
- graph node and relationship counts
- model identifier and experiment configuration

## Data and licensing

- Authored rules are documented in `sources/rules/README.md`.
- UMLS data are governed by the UMLS Metathesaurus license and are not
  distributed here.
- USDA data are obtained separately from USDA FoodData Central and are not
  distributed in this repository.

Users are responsible for complying with the terms of each external data
provider.
