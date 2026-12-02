# Reviewer reproduction guide

This guide separates exact result reproduction from optional live replication.
All commands are run from the repository root.

## 1. Environment

### Option A: Python virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Option B: Conda

```bash
conda env create -f environment.yml
conda activate ambiguity-mitigation-agent
```

No GPU is required.

## 2. Recompute the available manuscript analyses

```bash
python evaluation/evaluate_final_report.py
python evaluation/recall5_overall.py
python evaluation/uncertainty_entropy.py --allow-partial
python evaluation/table5_between_model_variation.py
```

These commands recompute the full-test tables, the overall Recall@5 columns,
the repeated-generation entropy analyses, and the between-model mean and
population-SD values shown in Figure 1. They make no API or Neo4j calls.

The released Basic/RaR diagnosis repetitions reproduce the exact-string
columns of Table 3. Their frozen clinical-category assignments are still
required for the corresponding category-entropy columns, so the partial flag
remains necessary for the current package.

For Table 4, the corrected Basic/RaR repetitions using probes 5 and 98 are
pending deposit. The probe-0 development files are preserved under
`results/legacy/` and excluded from reviewer-facing analysis. Consequently,
the current generated Table 4 audit contains the five available Agent rows.

## 3. Regenerate the reported metrics

```bash
python evaluation/evaluate_final_report.py
```

This deterministically regenerates:

- `results/release_v1/metrics/` and
- `results/release_v1/COMPARISON_REPORT.md`.

The frozen prediction files are never modified.

## 4. Rebuild and import FoodSafetyKG

Obtain the licensed UMLS 2025AA source files and the USDA FoodData Central full
CSV release dated 18 December 2025, verify the hashes recorded in the
FoodSafetyKG README, and build the reported full graph:

```bash
cd src/openCHA/knowledge_graphs/foodkg
python scripts/build_foodkg_general.py --root .
```

The reported component counts are listed in the FoodSafetyKG README and
Supplementary Table 3. The 714-node/5,016-relation build produced with
`--no-usda --no-umls` is only a smoke test and is not the reported graph.

To run food experiments, import the generated `nodes/` and `edges/` folders
into a dedicated Neo4j database by following the FoodSafetyKG README. The
`--clear` flag deletes the selected database and is never required for the
offline reviewer check.

Validate the import plan without credentials or a database connection:

```bash
python scripts/import_foodkg_to_neo4j.py --dry-run
```

## 5. Validate and run the food experiment

Validate all inputs and model IDs without API calls:

```bash
python src/openCHA/experiments/food_ambiguity/run_food_pomdp_sweep.py --help
```

For a two-row live smoke test, set the provider keys in your environment and
run:

```bash
python src/openCHA/experiments/food_ambiguity/run_food_pomdp_sweep.py \
  --models gpt5 claude gemini llama mistral \
  --n 2
```

New files must be written outside `results/release_v1/`.

## 6. Validate and run the diagnosis experiment

Validate the dataset, reference mapping, model configuration, and output path:

```bash
python src/openCHA/experiments/diagnostic_ambiguity/run_diagnostic_agent.py \
  --dry-run
```

The live diagnosis pipeline additionally requires:

- a locally licensed UMLS release;
- a built and imported symptom-diagnosis KG;
- `NEO4J_PASSWORD`; and
- `OPENAI_API_KEY`.

After following the symptom KG README:

```bash
python src/openCHA/experiments/diagnostic_ambiguity/run_diagnostic_agent.py \
  --n 10
```

New output is written under `results/working/diagnostic_ambiguity/`.

## 7. Reproducibility interpretation

The frozen predictions reproduce the reported results exactly. Live
commercial LLM calls are replications: a provider may update its served
snapshot or return a different valid response. Every new live output therefore
records the requested model ID and, when provided by the API, the
provider-returned model ID.

The symptom KG build requires licensed UMLS 2025AA files. The expected archive
name, source hashes, and graph counts are recorded in the DxSxKG README.

## 8. Outputs are protected

Supported runners write only to `results/working/`. They do not overwrite
`results/release_v1/`. The release verifier fails if any frozen artifact
changes.
