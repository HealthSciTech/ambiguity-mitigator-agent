# Symptom–Diagnosis Knowledge Graph

This folder builds the reported diagnosis-symptom knowledge graph (DxSxKG)
from the licensed UMLS 2025AA Metathesaurus release. Benchmark CSV files are
used for terminology alignment and evaluation; they do not contribute
diagnosis-symptom relations to the reported graph.

Generated UMLS-derived files are intentionally not committed. A reviewer can
rebuild them after obtaining UMLS access and placing the required source files
in `sources/umls/`.

The reported archive was `umls-2025AA-metathesaurus-full.zip`; its source files
were timestamped 28 April 2025. Verify the following SHA-256 hashes before an
exact reconstruction:

```text
MRCONSO.RRF  bfb75116adc9f0308025ea90c05b5c356896198d307687b820979e6bf782f058
MRREL.RRF    44d896e9ff8046b38a0ebd15e40615314e12ef37d0d99901bb3976014b1cbfd7
MRSTY.RRF    2712ae33d6450492a0415ea9d3291dc6cee6e0b19b89df7081044515b69f227a
```

The reported graph contains 129,815 diagnosis nodes, 340,842 symptom nodes,
82,813 `HAS_SYMPTOM` relations, and 1,400 `IS_A` relations.

## What is kept in Git

```text
symptom_diagnosis/
├── README.md
├── .gitignore
├── configs/
│   ├── manual_cui_overrides.yaml
│   └── manual_synonyms.yaml
├── scripts/
│   ├── umls_extractor.py
│   ├── align_dataset_to_umls.py
│   ├── build_hybrid_dxsxkg.py
│   ├── build_dx_hierarchy.py
│   ├── filter_isa_edges.py
│   ├── build_dxsxkg.py
│   ├── check_coverage.py
│   └── import_to_neo4j.py
├── sources/
│   └── umls/
│       └── README.md
└── output/
    └── README.md
```

The reported build uses the extractor, alignment, hierarchy, assembler,
coverage, and import scripts. `build_hybrid_dxsxkg.py` is retained only as a
historical development utility and is not used to construct the reported
graph. `output/` contains generated artifacts only.

## Requirements

- Python 3.10 or newer
- `pandas`
- `PyYAML`
- `neo4j` (only for the optional database import)
- The licensed UMLS 2025AA Metathesaurus release containing:
  - `MRCONSO.RRF`
  - `MRREL.RRF`
  - `MRSTY.RRF`

Install the Python packages in the project environment:

```bash
python -m pip install pandas PyYAML neo4j
```

UMLS files are governed by the
[UMLS license](https://www.nlm.nih.gov/research/umls/knowledge_sources/metathesaurus/release/license_agreement.html).
Do not commit them or generated vocabulary exports without confirming that
redistribution is permitted.

## Input data

Run these commands from this directory:

```bash
cd src/openCHA/knowledge_graphs/symptom_diagnosis
```

The default project layout expects benchmark files at:

```text
../../data/symptom_diagnosis/
├── train_patient_dx_symptoms.csv
├── val_patient_dx_symptoms.csv
├── test_patient_dx_symptoms.csv
└── check_patient_dx_symptoms.csv
```

The alignment script reads the benchmark terminology only to map names to UMLS
concepts. The test partition and the other benchmark splits do not contribute
relations to DxSxKG. Freeze both mapping files in `configs/` before evaluation.

## Build

1. Extract strict UMLS diagnosis/symptom nodes and relationships.

```bash
python scripts/umls_extractor.py \
  --umls_dir sources/umls \
  --out_dir output \
  --mode strict
```

2. Align dataset terminology to UMLS CUIs.

```bash
python scripts/align_dataset_to_umls.py \
  --data_dir ../../data/symptom_diagnosis \
  --nodes_csv output/nodes_strict.csv \
  --norm2cuis output/norm2cuis_strict.json \
  --synonyms configs/manual_synonyms.yaml \
  --cui_overrides configs/manual_cui_overrides.yaml \
  --out_dir output
```

Do not enable `--allow_partial` for a final build unless every resulting
low-confidence match has been independently reviewed.

3. Extract and filter the diagnosis hierarchy.

```bash
python scripts/build_dx_hierarchy.py \
  --mrrel sources/umls/MRREL.RRF \
  --dx_alignment output/dx_alignment.csv \
  --nodes_csv output/nodes_strict.csv \
  --out_dir output \
  --max_hops 2

python scripts/filter_isa_edges.py \
  --isa_edges output/isa_edges.csv \
  --mrsty sources/umls/MRSTY.RRF \
  --out_dir output
```

Review `output/filter_report.txt` and
`output/isa_edges_removed.csv` before continuing.

4. Assemble the final CSV graph from UMLS relations.

```bash
python scripts/build_dxsxkg.py \
  --nodes_csv output/nodes_strict.csv \
  --edges_csv output/edges_strict.csv \
  --isa_csv output/isa_edges_filtered.csv \
  --dx_align output/dx_alignment.csv \
  --sx_align output/sx_alignment.csv \
  --out_dir output/kg
```

5. Run the build-time coverage check.

```bash
python scripts/check_coverage.py \
  --kg_dir output/kg \
  --data ../../data/symptom_diagnosis \
  --splits train val test \
  --dx_align output/dx_alignment.csv \
  --sx_align output/sx_alignment.csv \
  --out output/coverage_report.txt \
  --missing_csv output/missing_edges.csv
```

The command is a read-only coverage check. Missing benchmark relations must not
be inserted into the graph to make it pass. Do not treat a graph as final
merely because `build_dxsxkg.py` completed; confirm the reported counts above.

## Optional Neo4j import

Validate the export without connecting:

```bash
python scripts/import_to_neo4j.py \
  --kg_dir output/kg \
  --dry-run
```

Import it without placing credentials in scripts or command history:

```bash
export NEO4J_URI='bolt://localhost:7687'
export NEO4J_USER='neo4j'
export NEO4J_PASSWORD='your-password'
export NEO4J_DATABASE='neo4j'

python scripts/import_to_neo4j.py --kg_dir output/kg
```

`--clear` deletes every node and relationship in the selected database and
requires typed confirmation.

## Provenance and manual decisions

`configs/manual_synonyms.yaml` contains manually authored aliases for
dataset-specific terminology. `configs/manual_cui_overrides.yaml` records
explicit choices for ambiguous mappings, including the general Anxiety symptom
instead of an over-specific finding or a diagnosis CUI. The alignment script rejects an override when
the CUI is absent from the extracted nodes or has the wrong node label.

These mappings are part of the method and should be versioned, independently
reviewed, and reported. The final graph assembler does not inject handcrafted
diagnosis–symptom edges.

UMLS semantic types and benchmark roles are not always identical. For example,
a term used as a symptom by the benchmark may be typed as a disorder in UMLS.
When an aligned CUI is used in the opposite role, `build_dxsxkg.py` creates a
second role row with the same CUI and terminology. Counts of these role
projections are written to `kg_manifest.json`; no clinical edge is added by
this operation.

## Reproducibility checklist

- Record the UMLS release version and extraction mode.
- Keep raw UMLS files and generated exports out of Git.
- Record hashes or release identifiers for the benchmark CSVs.
- Freeze manual aliases and CUI overrides before held-out evaluation.
- Review collision, unmatched-term, hierarchy-filter, and coverage reports.
- Require the coverage command to exit successfully before evaluation.
- Never commit API keys, Neo4j passwords, direct patient identifiers, or raw
  licensed vocabulary files. The benchmark's opaque row identifiers are
  documented in `../../data/README.md`.
