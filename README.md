# Ambiguity Mitigation Agent for Health Queries

Review-stage reproducibility package for **A knowledge-guided agentic framework
for mitigating patient-context ambiguity in health queries**.

The framework grounds an underspecified query in a task-specific knowledge
graph, retrieves plausible hypotheses, asks an information-gain-maximizing
clarification question, updates the hypotheses after the answer, and supplies a
clarified record to an otherwise unchanged downstream language model.

## Release status

| Manuscript component | Reproducibility status |
|---|---|
| Tables 1 and 2 | Complete from frozen row-level outputs |
| Table 3 | Exact-string counts and entropy complete; frozen Basic/RaR category assignments pending |
| Table 4 | Agent rows complete; corrected Basic/RaR repetitions for probes 5 and 98 pending |
| Figure 1 | Conceptual schematic; no computational regeneration required |
| Full-test model-comparison analyses | Complete from the frozen release |

The strict audit fails closed until both pending artifact sets are deposited.
Earlier Table 4 files using probes 0 and 98 are retained under `results/legacy/`
for provenance and are excluded from the manuscript release.

> **Research use only.** This software is not a medical device and must not be
> used for diagnosis, treatment or individualized dietary advice.

## Evaluated tasks

| Task | Benchmark | Output |
|---|---:|---|
| Symptom-based diagnosis retrieval | 1,034 synthetic Synthea cases | Ranked diagnoses and `ANSWER`/`PARTIAL`/`ABSTAIN` state |
| Dietary-safety classification | 487 authored queries | Binary `OK`/`NOT_OK` decision |

The diagnosis agent receives incomplete symptoms and obtains missing symptoms
only through simulated clarification answers. In the food task, the agent
begins with the ambiguous query and elicits the hidden condition; the frozen
Basic and RaR configurations are context-available prompting controls.

## Third-party baseline

The Rephrase-and-Respond (RaR) baseline was evaluated using the authors'
official implementation:

> Deng, Y., Zhang, W., Chen, Z. & Gu, Q. *Rephrase and Respond: Let Large
> Language Models Ask Better Questions for Themselves*. arXiv:2311.04205.

Official repository:
[uclaml/Rephrase-and-Respond](https://github.com/uclaml/Rephrase-and-Respond)

The original RaR source code was used without modification and is not
redistributed in this repository. This repository contains only the
study-specific configuration, prompts, and frozen outputs required to reproduce
our evaluation.

## Reviewer quick start

Python 3.11 or newer is recommended. Create an environment and install the
dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the review-stage audit without API or Neo4j calls:

```bash
python reproduce_results.py --release-only --allow-partial
```

The underlying analysis commands are:

```bash
python evaluation/evaluate_final_report.py
python evaluation/recall5_overall.py
python evaluation/uncertainty_entropy.py --allow-partial
python evaluation/table5_between_model_variation.py
```

The `--allow-partial` flag acknowledges only the two artifact gaps listed
above; it does not relax any available-data integrity check. The audit verifies
the release manifest, regenerates all supported analyses, runs the offline test
suite and validates both experiment entry points. Generated files are written
under `results/release_v1/metrics/` and
`results/release_v1/analysis_out/`.

For a compact map of the released evidence, see the
[reviewer guide](docs/REVIEWER_GUIDE.md). The full audit contract is documented
in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Repository contents

```text
evaluation/                    manuscript evaluation and entropy scripts
results/release_v1/            frozen row-level outputs and manifests
src/openCHA/data/              benchmark inputs and provenance
src/openCHA/experiments/       live and offline experiment runners
src/openCHA/knowledge_graphs/  DxSxKG and FoodSafetyKG builders
src/openCHA/tasks/ambiguity/   ambiguity-agent implementations
tests/                         offline logic and integrity tests
```

The evaluation scripts were adapted to this repository and aligned with the
final manuscript's scoring policies. Duplicate benchmark copies were not added
because they are byte-identical to the datasets already under
`src/openCHA/data/`.

## Knowledge graphs

**DxSxKG.** The reported graph was constructed from UMLS 2025AA and contains
129,815 diagnosis nodes, 340,842 symptom nodes, 82,813 `HAS_SYMPTOM` relations,
and 1,400 `IS_A` relations. Benchmark splits do not contribute graph relations.

**FoodSafetyKG.** The reported graph integrates the USDA FoodData Central full
CSV release dated 18 December 2025, UMLS 2025AA condition concepts, and the
clinical-guideline rule registry. The complete graph was available throughout
evaluation. The documented 714-node/5,016-relation build is only a lightweight
development smoke test, not the reported graph.

Raw UMLS files and the large USDA export are not redistributed. The exact
archive names, SHA-256 hashes, build commands, and reported graph counts are
recorded in the knowledge-graph READMEs.

## Metrics

- Diagnosis exact metrics use case-insensitive equality after trimming and
  whitespace normalization.
- Selective diagnosis outcomes use answered cases; overall outcomes include all
  1,034 cases and score abstentions as incorrect.
- Secondary ICD-10 outcomes use a frozen mapping table checked by the authors
  against UMLS 2025AA. The 11 broader diagnostic categories were derived from
  the corresponding UMLS hierarchy. The final table was not independently
  clinician-adjudicated.
- For food safety, `NOT_OK` is the positive class. False-negative and
  false-positive rates use class-conditional denominators.
- Repeated-generation entropy measures output consistency, not correctness.

## Live replication

The reported condition-elicitation food runner is:

```bash
python src/openCHA/experiments/food_ambiguity/run_food_pomdp_sweep.py --help
```

Live replication requires licensed source data, Neo4j, and provider
credentials. Hosted model outputs may change, so a live call is a replication
rather than a byte-identical regeneration. Live runs must not overwrite
`results/release_v1/`.

## Data, licensing, and citation

The diagnosis benchmark contains synthetic records and no real patient data.
UMLS files, generated UMLS databases, and API credentials are excluded.

OpenCHA-derived code remains subject to the upstream MIT licence. No reuse
licence is granted for newly authored code, benchmarks, rules, results or
documentation in this review pre-release; those materials remain all rights
reserved pending author agreement. See `LICENSE`. Citation metadata are
provided in `CITATION.cff`.
