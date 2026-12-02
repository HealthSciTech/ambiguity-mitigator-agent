# Diagnostic ambiguity experiment

## Method

The benchmark starts from visible symptoms, retrieves a KG-constrained
diagnostic hypothesis set, selects clarification symptoms by information
gain, and simulates yes/no answers using hidden symptoms in the dataset.
The final model verifies or ranks only within the candidate set.

The answer simulation is an evaluation harness. A live tool must ask the user.

Exact published metrics are reproduced from the frozen result files with
`verify_release.py`; a new live model run may differ because provider responses
and model snapshots are not under repository control.

## Run

From the repository root:

First validate the complete run configuration without credentials, API calls,
or a Neo4j connection:

```bash
python src/openCHA/experiments/diagnostic_ambiguity/run_diagnostic_agent.py \
  --dry-run
```

For a live run, configure the external services and start with a small smoke
test:

```bash
export PYTHONPATH="$PWD/src"
export OPENAI_API_KEY="..."
export NEO4J_PASSWORD="..."

python src/openCHA/experiments/diagnostic_ambiguity/run_diagnostic_agent.py \
  --n 10
```

The output is written to
`results/working/diagnostic_ambiguity/agentic_gpt5.csv`.

Additional final-model sweeps:

```bash
python src/openCHA/experiments/diagnostic_ambiguity/run_final_llm_sweep.py \
  --model claude --n 10
```

Use `--all` only after setting every required provider key. Each output row
records the provider and exact provider model ID.

## Release-v1 compatibility

The runner explicitly enables the two historical compatibility behaviors
described in `REPRODUCIBILITY.md`. They are preserved because the existing
results cannot be rerun. Do not describe them as new clinical best practices.

## Reference mapping

`diagnosis_lookup_release_v1.csv` is the frozen author-checked reference used
by the evaluator. ICD-10-CM assignments were checked against UMLS 2025AA, and
the 11 broader diagnostic categories were derived from the corresponding UMLS
hierarchy. The
mapping was not independently clinician-adjudicated; ICD/category agreement is
therefore a secondary outcome.
